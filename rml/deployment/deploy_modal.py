"""Phase 8 (optional) — serverless GPU inference on Modal.com.

Deploys the FastAPI app to Modal with a T4/A10G GPU that scales to zero when idle.

    pip install modal
    modal token new                      # one-time auth
    modal deploy deployment/deploy_modal.py

Then hit the printed URL, e.g. ``https://<you>--rlhf-dpo-api-fastapi-app.modal.run``.

Set the SFT/DPO adapter Hub repos via Modal secrets or the env dict below so the
container pulls them at cold start (or bake them into the image).
"""
from __future__ import annotations

import modal

APP_NAME = "rlhf-dpo-api"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "transformers>=4.44", "peft>=0.12", "accelerate>=0.33",
        "bitsandbytes", "sentencepiece", "fastapi>=0.111", "pydantic>=2.7",
        "huggingface_hub",
    )
    # Bring the project code into the image.
    .add_local_dir("..", remote_path="/root/project", copy=True)
)

app = modal.App(APP_NAME)

# Cache HF downloads across cold starts.
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="T4",
    volumes={"/cache": hf_cache},
    scaledown_window=300,   # keep warm 5 min after last request
    timeout=600,
    # secrets=[modal.Secret.from_name("hf-token")],  # if adapters are private
)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def fastapi_app():
    import os
    import sys

    os.environ.setdefault("HF_HOME", "/cache/huggingface")
    sys.path.insert(0, "/root/project")

    # Pull adapters from the Hub if configured.
    sft = os.getenv("SFT_ADAPTER")
    dpo = os.getenv("DPO_ADAPTER")
    if sft or dpo:
        from huggingface_hub import snapshot_download
        from config import DPO_ADAPTER_DIR, SFT_ADAPTER_DIR
        if sft:
            snapshot_download(sft, local_dir=str(SFT_ADAPTER_DIR))
        if dpo:
            snapshot_download(dpo, local_dir=str(DPO_ADAPTER_DIR))

    from backend.main import app as web_app  # FastAPI instance (loads models on startup)
    return web_app
