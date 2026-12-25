"""Phase 3 — reward model training (Bradley-Terry) with TRL's RewardTrainer.

Loads the SFT model as the base, attaches a scalar reward head
(``AutoModelForSequenceClassification`` with ``num_labels=1``), and trains so that
``reward(chosen) > reward(rejected)`` on the pairwise preference data.

Also reports pairwise accuracy (% of pairs where chosen scores higher).

Usage::

    python -m training.reward_model
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (  # noqa: E402
    BASE_MODEL, LORA_ALPHA, LORA_DROPOUT, LORA_R, LORA_TARGET_MODULES,
    MAX_SEQ_LEN, PREFERENCES_PATH, REWARD_MODEL_DIR, SFT_ADAPTER_DIR,
    SYSTEM_PROMPT, ensure_dirs,
)


def build_dataset(tokenizer, data_path: Path, max_len: int):
    from datasets import load_dataset

    ds = load_dataset("json", data_files=str(data_path), split="train")

    def fmt(prompt: str, answer: str) -> str:
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ],
            tokenize=False,
        )

    def preprocess(ex):
        chosen = tokenizer(fmt(ex["prompt"], ex["chosen"]),
                           truncation=True, max_length=max_len)
        rejected = tokenizer(fmt(ex["prompt"], ex["rejected"]),
                             truncation=True, max_length=max_len)
        return {
            "input_ids_chosen": chosen["input_ids"],
            "attention_mask_chosen": chosen["attention_mask"],
            "input_ids_rejected": rejected["input_ids"],
            "attention_mask_rejected": rejected["attention_mask"],
        }

    return ds.map(preprocess, remove_columns=ds.column_names)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reward model training.")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--data", type=Path, default=PREFERENCES_PATH)
    ap.add_argument("--sft-adapter", type=Path, default=SFT_ADAPTER_DIR)
    ap.add_argument("--out", type=Path, default=REWARD_MODEL_DIR)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from trl import RewardConfig, RewardTrainer

    ensure_dirs()
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=1,
        torch_dtype=torch.bfloat16 if bf16 else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    # Warm-start from the SFT adapter when it exists, then train a fresh LoRA on top.
    if args.sft_adapter.exists():
        try:
            model = PeftModel.from_pretrained(model, str(args.sft_adapter))
            model = model.merge_and_unload()
            print(f"Merged SFT adapter from {args.sft_adapter}")
        except Exception as exc:  # noqa: BLE001
            print(f"Could not load SFT adapter ({exc}); using base weights.")

    peft_config = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES, bias="none",
        task_type="SEQ_CLS",
    )

    dataset = build_dataset(tokenizer, args.data, MAX_SEQ_LEN)
    split = dataset.train_test_split(test_size=0.1, seed=42)

    reward_config = RewardConfig(
        output_dir=str(args.out / "_checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=bf16,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        max_length=MAX_SEQ_LEN,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = RewardTrainer(
        model=model,
        args=reward_config,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(str(args.out))

    metrics = trainer.evaluate()
    acc = metrics.get("eval_accuracy")
    if acc is not None:
        print(f"Pairwise accuracy (chosen > rejected): {acc:.2%}")
    print(f"Saved reward model to {args.out}")


if __name__ == "__main__":
    main()
