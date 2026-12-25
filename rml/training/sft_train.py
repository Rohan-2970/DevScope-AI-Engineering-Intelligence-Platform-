"""Phase 2 — LoRA supervised fine-tuning with TRL's SFTTrainer.

Fine-tunes ``BASE_MODEL`` on the SFT data from Phase 1 and saves the LoRA adapter
to ``models/sft_adapter/``.

Usage::

    python -m training.sft_train
    python -m training.sft_train --epochs 3 --batch-size 4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (  # noqa: E402
    BASE_MODEL, LORA_ALPHA, LORA_DROPOUT, LORA_R, LORA_TARGET_MODULES,
    MAX_SEQ_LEN, SFT_ADAPTER_DIR, SFT_DATA_PATH, SYSTEM_PROMPT, ensure_dirs,
)


def build_dataset(tokenizer, data_path: Path):
    from datasets import load_dataset

    ds = load_dataset("json", data_files=str(data_path), split="train")

    def to_text(example):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["prompt"]},
            {"role": "assistant", "content": example["response"]},
        ]
        return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

    return ds.map(to_text, remove_columns=ds.column_names)


def main() -> None:
    ap = argparse.ArgumentParser(description="LoRA SFT training.")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--data", type=Path, default=SFT_DATA_PATH)
    ap.add_argument("--out", type=Path, default=SFT_ADAPTER_DIR)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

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
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )

    dataset = build_dataset(tokenizer, args.data)

    sft_config = SFTConfig(
        output_dir=str(args.out / "_checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=bf16,
        logging_steps=10,
        save_strategy="epoch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_seq_length=MAX_SEQ_LEN,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        peft_config=peft_config,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    print(f"Saved SFT adapter to {args.out}")


if __name__ == "__main__":
    main()
