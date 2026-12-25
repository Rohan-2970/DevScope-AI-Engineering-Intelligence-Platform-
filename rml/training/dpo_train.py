"""Phase 4 — DPO alignment with TRL's DPOTrainer.

* Policy model:    base model + SFT adapter (trainable LoRA on top).
* Reference model: the frozen SFT policy (TRL builds it automatically when a
  PEFT model is passed — no separate copy needed).

Trains on the same pairwise preference data and logs the standard DPO metrics:
``rewards/chosen``, ``rewards/rejected``, ``rewards/margins``,
``rewards/accuracies``. Saves the aligned adapter to ``models/dpo_adapter/``.

Usage::

    python -m training.dpo_train
    python -m training.dpo_train --beta 0.1 --lr 5e-5 --epochs 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (  # noqa: E402
    BASE_MODEL, DPO_ADAPTER_DIR, LORA_ALPHA, LORA_DROPOUT, LORA_R,
    LORA_TARGET_MODULES, MAX_SEQ_LEN, PREFERENCES_PATH, SFT_ADAPTER_DIR,
    SYSTEM_PROMPT, ensure_dirs,
)


def build_dataset(tokenizer, data_path: Path):
    from datasets import load_dataset

    ds = load_dataset("json", data_files=str(data_path), split="train")

    def to_dpo(ex):
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ex["prompt"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        return {"prompt": prompt, "chosen": ex["chosen"], "rejected": ex["rejected"]}

    return ds.map(to_dpo, remove_columns=ds.column_names)


def main() -> None:
    ap = argparse.ArgumentParser(description="DPO alignment training.")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--data", type=Path, default=PREFERENCES_PATH)
    ap.add_argument("--sft-adapter", type=Path, default=SFT_ADAPTER_DIR)
    ap.add_argument("--out", type=Path, default=DPO_ADAPTER_DIR)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    ensure_dirs()
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16 if bf16 else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    # Start the policy from the SFT adapter, then train a new LoRA on top.
    if args.sft_adapter.exists():
        model = PeftModel.from_pretrained(model, str(args.sft_adapter))
        model = model.merge_and_unload()
        print(f"Merged SFT adapter from {args.sft_adapter}")

    peft_config = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES, bias="none",
        task_type="CAUSAL_LM",
    )

    dataset = build_dataset(tokenizer, args.data)

    dpo_config = DPOConfig(
        output_dir=str(args.out / "_checkpoints"),
        beta=args.beta,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=bf16,
        logging_steps=10,
        save_strategy="epoch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        max_length=MAX_SEQ_LEN,
        max_prompt_length=MAX_SEQ_LEN // 2,
        report_to="none",
    )

    # ref_model=None + a peft_config makes TRL use the adapter-disabled base as the
    # frozen reference, so we don't need a second model copy in memory.
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_config,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(str(args.out))

    # Surface the final DPO reward metrics.
    last = trainer.state.log_history[-1] if trainer.state.log_history else {}
    for key in ("rewards/chosen", "rewards/rejected", "rewards/margins",
                "rewards/accuracies"):
        if key in last:
            print(f"{key}: {last[key]:.4f}")
    print(f"Saved DPO-aligned adapter to {args.out}")


if __name__ == "__main__":
    main()
