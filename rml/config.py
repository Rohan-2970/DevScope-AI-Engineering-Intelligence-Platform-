"""Shared configuration for the RLHF/DPO alignment pipeline.

Every script imports from here so model ids, paths, and the target domain stay
consistent across data generation, training, and serving.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

PREFERENCES_PATH = DATA_DIR / "preferences.jsonl"
SFT_DATA_PATH = DATA_DIR / "sft.jsonl"

SFT_ADAPTER_DIR = MODELS_DIR / "sft_adapter"
REWARD_MODEL_DIR = MODELS_DIR / "reward_model"
DPO_ADAPTER_DIR = MODELS_DIR / "dpo_adapter"

# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
# Swap to "google/gemma-2-2b-it" to use Gemma instead of Qwen.
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_SEQ_LEN = int(os.getenv("MAX_SEQ_LEN", "1024"))

# LoRA — shared by SFT and DPO
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "v_proj"]

# --------------------------------------------------------------------------- #
# Domain
# --------------------------------------------------------------------------- #
DOMAIN = "career and technical advice"
SYSTEM_PROMPT = (
    "You are a sharp, practical career and technical mentor. You give specific, "
    "structured, actionable advice with concrete steps, examples, and trade-offs. "
    "You avoid vague filler and generic platitudes."
)


def ensure_dirs() -> None:
    """Create the data/ and models/ directories if they don't exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
