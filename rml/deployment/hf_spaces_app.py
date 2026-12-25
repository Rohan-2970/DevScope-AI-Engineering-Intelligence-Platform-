"""Phase 8 — Gradio app for HuggingFace Spaces (free GPU tier).

A self-contained Spaces entrypoint that loads the base + aligned models via the
shared ``backend.model_loader.ModelManager`` and exposes a "base vs aligned"
comparison UI. No separate FastAPI process needed — Gradio is the server here.

On Spaces, set this file as the app and add a ``requirements.txt`` (see
``deployment/README_hf.md``). Point ``SFT_ADAPTER`` / ``DPO_ADAPTER`` env vars at
Hub repos if the adapters aren't committed to the Space.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr  # noqa: E402

from backend.model_loader import manager  # noqa: E402

# Optionally pull adapters from the Hub into the expected local dirs.
def _maybe_download():
    from config import DPO_ADAPTER_DIR, SFT_ADAPTER_DIR
    sft_repo = os.getenv("SFT_ADAPTER")
    dpo_repo = os.getenv("DPO_ADAPTER")
    if sft_repo or dpo_repo:
        from huggingface_hub import snapshot_download
        if sft_repo:
            snapshot_download(sft_repo, local_dir=str(SFT_ADAPTER_DIR))
        if dpo_repo:
            snapshot_download(dpo_repo, local_dir=str(DPO_ADAPTER_DIR))


_maybe_download()
manager.load()


def compare(message: str, max_tokens: int):
    base, _ = manager.generate("base", message, [], max_tokens)
    aligned, _ = manager.generate("aligned", message, [], max_tokens)
    base_label = aligned_label = ""
    if manager.reward_loaded:
        try:
            base_label = f"  (reward: {manager.score(message, base):.2f})"
            aligned_label = f"  (reward: {manager.score(message, aligned):.2f})"
        except Exception:  # noqa: BLE001
            pass
    return f"{base}{base_label}", f"{aligned}{aligned_label}"


EXAMPLES = [
    "How should I negotiate my salary for a senior engineer offer?",
    "How do I transition into ML engineering from web development?",
    "What should a junior developer focus on in their first month?",
    "How do I prepare for a system design interview?",
]

with gr.Blocks(title="RLHF/DPO — Base vs Aligned", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🧭 RLHF / DPO — Base vs Aligned\n"
        "Ask a career/technical question. The **base** (SFT-only) and **DPO-aligned** "
        "models answer side by side. Reward scores show the measured improvement."
    )
    with gr.Row():
        msg = gr.Textbox(label="Your question", scale=4,
                         placeholder="How should I negotiate my salary?")
        max_tok = gr.Slider(64, 1024, value=384, step=32, label="Max tokens", scale=1)
    btn = gr.Button("Compare", variant="primary")
    with gr.Row():
        base_out = gr.Textbox(label="● Base (SFT only)", lines=12)
        aligned_out = gr.Textbox(label="● Aligned (DPO)", lines=12)
    gr.Examples(EXAMPLES, inputs=msg)
    btn.click(compare, inputs=[msg, max_tok], outputs=[base_out, aligned_out])
    msg.submit(compare, inputs=[msg, max_tok], outputs=[base_out, aligned_out])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
