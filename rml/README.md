# RLHF / DPO Alignment Pipeline

An end-to-end **RLHF/DPO alignment pipeline** for a domain-specific LLM assistant
(domain: **career / technical advice**). It fine-tunes a small open-source model,
trains a reward model, runs DPO alignment, and ships a FastAPI backend + React UI
with a **"base vs aligned"** toggle, plus a marketing/showcase website.

```
Pretraining ──▶ SFT (LoRA) ──▶ Reward Model ──▶ DPO ──▶ Aligned Model
```

## Pipeline at a glance

| Phase | What | Output |
|-------|------|--------|
| 1 | Data generation (preference + SFT data) | `data/*.jsonl` |
| 2 | LoRA supervised fine-tuning | `models/sft_adapter/` |
| 3 | Reward model training (Bradley-Terry) | `models/reward_model/` |
| 4 | DPO alignment | `models/dpo_adapter/` |
| 5 | FastAPI inference server (base vs aligned) | `backend/` |
| 6 | React + TS chat UI (split screen) | `frontend/` |
| 7 | Showcase website | `website/` |
| 8 | Deployment configs (HF Spaces, Docker, Modal) | `deployment/` |

## Base model

`Qwen/Qwen2.5-1.5B-Instruct` — small enough for a free Colab T4. You can swap to
`google/gemma-2-2b-it` by changing `BASE_MODEL` in `config.py`.

## Quick start

```bash
# 0. Install
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Generate data (needs ANTHROPIC_API_KEY, or pass --mock for offline synthetic data)
python -m data.generate_preferences --n 800 --out data/preferences.jsonl
python -m data.sft_data --n 2000 --out data/sft.jsonl

# 2-4. Train (GPU recommended — use the Colab notebooks in training/)
python -m training.sft_train
python -m training.reward_model
python -m training.dpo_train

# 5. Serve
uvicorn backend.main:app --reload --port 8000

# 6. Frontend
cd frontend && npm install && npm run dev
```

> **No GPU?** Use the Colab notebooks (`training/colab_sft.ipynb`,
> `training/colab_dpo.ipynb`). The data-generation step runs anywhere, and the
> data scripts support a `--mock` mode that needs no API key.

## Repo layout

```
.
├── config.py                 # shared config (model ids, paths, domain)
├── requirements.txt
├── data/                     # Phase 1 — data generation
├── training/                 # Phases 2-4 — SFT, reward model, DPO
├── backend/                  # Phase 5 — FastAPI inference server
├── frontend/                 # Phase 6 — React + TS chat UI
├── website/                  # Phase 7 — showcase site
└── deployment/               # Phase 8 — HF Spaces, Docker, Modal
```

## Tech stack

Qwen2.5 · LoRA (PEFT) · TRL (SFT / Reward / DPO) · bitsandbytes 4-bit ·
FastAPI · SSE streaming · React + TypeScript + Vite + Tailwind · HuggingFace Spaces · Modal.

## License

MIT
