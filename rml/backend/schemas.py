"""Pydantic request/response schemas for the inference API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Turn(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[Turn] = Field(default_factory=list)
    max_tokens: int = 512
    stream: bool = False


class ChatResponse(BaseModel):
    response: str
    model: str  # "base" | "aligned"
    tokens_used: int


class CompareResponse(BaseModel):
    base: ChatResponse
    aligned: ChatResponse


class RewardRequest(BaseModel):
    prompt: str
    response: str


class RewardResponse(BaseModel):
    prompt: str
    response: str
    reward: float


class HealthResponse(BaseModel):
    status: str
    device: str
    base_loaded: bool
    aligned_loaded: bool
    reward_loaded: bool
