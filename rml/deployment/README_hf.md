---
title: RLHF DPO Career Assistant
emoji: 🧭
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: deployment/hf_spaces_app.py
pinned: false
license: mit
models:
  - Qwen/Qwen2.5-1.5B-Instruct
  - your-username/qwen2.5-1.5b-career-sft-lora
  - your-username/qwen2.5-1.5b-career-dpo-lora
---

# RLHF / DPO Career Assistant — Base vs Aligned

A live demo of LLM alignment. The same career/technical question is answered by a
**base** model (supervised fine-tuned only) and a **DPO-aligned** model, side by
side, with reward-model scores showing the measurable improvement.

## How it was built

`Qwen2.5-1.5B-Instruct` → **LoRA SFT** → **reward model** (Bradley-Terry) →
**DPO** alignment. See the [full pipeline repo](https://github.com/your-username/rlhf-dpo-pipeline).

## Running this Space

This Space runs the Gradio app in `deployment/hf_spaces_app.py`. Add a
`requirements.txt` at the repo root containing:

```
torch
transformers>=4.44
peft>=0.12
accelerate>=0.33
bitsandbytes
sentencepiece
gradio>=4.44
huggingface_hub
```

### Loading the adapters

Either commit `models/sft_adapter/` and `models/dpo_adapter/` to the Space, or set
these Space **secrets/variables** so the app downloads them from the Hub at startup:

| Variable       | Example value                                      |
|----------------|----------------------------------------------------|
| `SFT_ADAPTER`  | `your-username/qwen2.5-1.5b-career-sft-lora`        |
| `DPO_ADAPTER`  | `your-username/qwen2.5-1.5b-career-dpo-lora`        |
| `BASE_MODEL`   | `Qwen/Qwen2.5-1.5B-Instruct` (optional override)   |

On a free GPU Space, 4-bit quantization (bitsandbytes) keeps both adapters within
memory; the base weights are shared and adapters are swapped per request.
