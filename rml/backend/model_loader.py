"""Phase 5 — memory-efficient model loading for the inference server.

Loads ONE base model and attaches BOTH LoRA adapters to it (named "sft" and
"dpo"). At inference time we call ``set_adapter(...)`` to swap between them, so the
heavy base weights are shared instead of duplicated. Optionally loads the reward
model for scoring responses.

* 4-bit quantization via bitsandbytes when a GPU is available.
* Falls back to CPU (fp32) when there's no GPU.
* Degrades gracefully: if the trained adapters aren't present yet, it serves the
  raw base model so the API/UI still work end-to-end.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (  # noqa: E402
    BASE_MODEL, DPO_ADAPTER_DIR, REWARD_MODEL_DIR, SFT_ADAPTER_DIR, SYSTEM_PROMPT,
)


class ModelManager:
    """Holds the shared base model, both adapters, and the reward model."""

    def __init__(self) -> None:
        self.device = "cpu"
        self.tokenizer = None
        self.model = None              # PEFT model with "sft" + "dpo" adapters
        self.reward_model = None
        self.reward_tokenizer = None
        self.base_loaded = False
        self.aligned_loaded = False
        self.reward_loaded = False
        self._lock = threading.Lock()  # generation isn't thread-safe; serialize it

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        quant_config = self._maybe_quant_config()

        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=quant_config,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )

        self.model = self._attach_adapters(base)
        self.model.eval()
        self._load_reward_model(quant_config)

    def _maybe_quant_config(self):
        import torch
        if not torch.cuda.is_available():
            return None
        try:
            from transformers import BitsAndBytesConfig
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"bitsandbytes unavailable, running unquantized: {exc}")
            return None

    def _attach_adapters(self, base):
        """Attach SFT ('sft' / base) and DPO ('dpo' / aligned) adapters if present."""
        from peft import PeftModel

        model = base
        if SFT_ADAPTER_DIR.exists():
            model = PeftModel.from_pretrained(base, str(SFT_ADAPTER_DIR),
                                              adapter_name="sft")
            self.base_loaded = True
            print(f"Loaded SFT adapter as 'sft' from {SFT_ADAPTER_DIR}")
            if DPO_ADAPTER_DIR.exists():
                model.load_adapter(str(DPO_ADAPTER_DIR), adapter_name="dpo")
                self.aligned_loaded = True
                print(f"Loaded DPO adapter as 'dpo' from {DPO_ADAPTER_DIR}")
        else:
            print("No trained adapters found — serving the raw base model for both "
                  "'base' and 'aligned' endpoints (train the models first).")
        return model

    def _load_reward_model(self, quant_config):
        if not REWARD_MODEL_DIR.exists():
            print("No reward model found — /reward will return 503.")
            return
        import torch
        from peft import PeftModel
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer)
        try:
            base = AutoModelForSequenceClassification.from_pretrained(
                BASE_MODEL, num_labels=1,
                quantization_config=quant_config,
                torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
            )
            self.reward_model = PeftModel.from_pretrained(base, str(REWARD_MODEL_DIR))
            self.reward_model.eval()
            self.reward_tokenizer = AutoTokenizer.from_pretrained(REWARD_MODEL_DIR)
            if self.reward_tokenizer.pad_token is None:
                self.reward_tokenizer.pad_token = self.reward_tokenizer.eos_token
            self.reward_model.config.pad_token_id = self.reward_tokenizer.pad_token_id
            self.reward_loaded = True
            print(f"Loaded reward model from {REWARD_MODEL_DIR}")
        except Exception as exc:  # noqa: BLE001
            print(f"Failed to load reward model: {exc}")

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _select(self, which: str) -> None:
        """Activate the adapter for 'base' (sft) or 'aligned' (dpo)."""
        if not hasattr(self.model, "set_adapter"):
            return  # raw base model, nothing to switch
        if which == "aligned" and self.aligned_loaded:
            self.model.set_adapter("dpo")
        elif self.base_loaded:
            self.model.set_adapter("sft")

    def _build_inputs(self, message: str, history: list[dict]):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in history:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": message})
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer(text, return_tensors="pt").to(self.model.device)

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #
    def generate(self, which: str, message: str, history: list[dict],
                 max_tokens: int) -> tuple[str, int]:
        import torch

        with self._lock:
            self._select(which)
            inputs = self._build_inputs(message, history)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            gen = out[0][inputs["input_ids"].shape[1]:]
            text = self.tokenizer.decode(gen, skip_special_tokens=True).strip()
            return text, int(gen.shape[0])

    def stream(self, which: str, message: str, history: list[dict],
               max_tokens: int) -> Iterator[str]:
        """Yield generated tokens incrementally for SSE."""
        import torch
        from transformers import TextIteratorStreamer

        with self._lock:
            self._select(which)
            inputs = self._build_inputs(message, history)
            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            kwargs = dict(
                **inputs, max_new_tokens=max_tokens, do_sample=True,
                temperature=0.7, top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id, streamer=streamer,
            )
            thread = threading.Thread(target=self.model.generate, kwargs=kwargs)
            thread.start()
            for token in streamer:
                if token:
                    yield token
            thread.join()

    def score(self, prompt: str, response: str) -> float:
        """Scalar reward for a (prompt, response) pair."""
        import torch

        if not self.reward_loaded:
            raise RuntimeError("reward model not loaded")
        text = self.reward_tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
            tokenize=False,
        )
        inputs = self.reward_tokenizer(
            text, return_tensors="pt", truncation=True, max_length=1024
        ).to(self.reward_model.device)
        with torch.no_grad():
            logits = self.reward_model(**inputs).logits
        return float(logits[0][0].item())


# Module-level singleton used by the FastAPI app.
manager = ModelManager()
