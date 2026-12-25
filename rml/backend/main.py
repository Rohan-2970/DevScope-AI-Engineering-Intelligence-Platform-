"""Phase 5 — FastAPI inference server.

Endpoints:
    POST /chat/base      — SFT (base) model
    POST /chat/aligned   — DPO-aligned model
    POST /chat/compare   — both, in parallel
    POST /reward         — scalar reward for a (prompt, response) pair
    GET  /health         — health check

Streaming: pass ``"stream": true`` to /chat/base or /chat/aligned for an SSE
token stream, or use GET /chat/base/stream?message=... directly from EventSource.

Run:  uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.model_loader import manager
from backend.schemas import (ChatRequest, ChatResponse, CompareResponse,
                             HealthResponse, RewardRequest, RewardResponse)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models once at startup (blocking call run in a worker thread).
    await asyncio.to_thread(manager.load)
    yield


app = FastAPI(title="RLHF/DPO Alignment API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten for production
    allow_methods=["*"],
    allow_headers=["*"],
)


def _history(req: ChatRequest) -> list[dict]:
    return [t.model_dump() for t in req.history]


async def _chat(which: str, req: ChatRequest):
    if req.stream:
        return _sse(which, req)
    text, tokens = await asyncio.to_thread(
        manager.generate, which, req.message, _history(req), req.max_tokens
    )
    return ChatResponse(response=text, model=which, tokens_used=tokens)


def _sse(which: str, req: ChatRequest) -> StreamingResponse:
    history = _history(req)

    async def event_gen():
        it = iter(manager.stream(which, req.message, history, req.max_tokens))
        while True:
            # Pull each token off the (blocking) generator in a worker thread so the
            # event loop stays responsive.
            token = await asyncio.to_thread(next, it, None)
            if token is None:
                break
            yield f"data: {json.dumps({'token': token, 'model': which})}\n\n"
        yield f"data: {json.dumps({'done': True, 'model': which})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/chat/base", response_model=ChatResponse)
async def chat_base(req: ChatRequest):
    return await _chat("base", req)


@app.post("/chat/aligned", response_model=ChatResponse)
async def chat_aligned(req: ChatRequest):
    return await _chat("aligned", req)


@app.post("/chat/compare", response_model=CompareResponse)
async def chat_compare(req: ChatRequest):
    # Run both in parallel worker threads.
    history = _history(req)
    base_task = asyncio.to_thread(
        manager.generate, "base", req.message, history, req.max_tokens)
    aligned_task = asyncio.to_thread(
        manager.generate, "aligned", req.message, history, req.max_tokens)
    (b_text, b_tok), (a_text, a_tok) = await asyncio.gather(base_task, aligned_task)
    return CompareResponse(
        base=ChatResponse(response=b_text, model="base", tokens_used=b_tok),
        aligned=ChatResponse(response=a_text, model="aligned", tokens_used=a_tok),
    )


@app.post("/reward", response_model=RewardResponse)
async def reward(req: RewardRequest):
    if not manager.reward_loaded:
        raise HTTPException(status_code=503, detail="reward model not loaded")
    score = await asyncio.to_thread(manager.score, req.prompt, req.response)
    return RewardResponse(prompt=req.prompt, response=req.response, reward=score)


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        device=manager.device,
        base_loaded=manager.base_loaded,
        aligned_loaded=manager.aligned_loaded,
        reward_loaded=manager.reward_loaded,
    )
