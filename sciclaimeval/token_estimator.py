"""Estimate token usage for VLM API calls without making actual requests."""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None


def count_text_tokens(text: str) -> int:
    """Count tokens using tiktoken (cl100k_base), fall back to word-based estimate."""
    if _ENC is not None:
        return len(_ENC.encode(text))
    # Rough fallback: ~4 chars per token
    return max(1, len(text) // 4)


def estimate_image_tokens_openai(b64: str) -> int:
    """Estimate image tokens for OpenAI models (high detail).

    OpenAI tiles the image into 512x512 patches after scaling the shortest
    side to fit within 2048x2048. Each tile costs 170 tokens + 85 base.
    """
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw))
    w, h = img.size

    # Scale so longest side <= 2048
    if max(w, h) > 2048:
        scale = 2048 / max(w, h)
        w, h = int(w * scale), int(h * scale)

    # Scale so shortest side <= 768
    if min(w, h) > 768:
        scale = 768 / min(w, h)
        w, h = int(w * scale), int(h * scale)

    tiles_w = math.ceil(w / 512)
    tiles_h = math.ceil(h / 512)
    return 85 + 170 * tiles_w * tiles_h


def estimate_image_tokens_anthropic(b64: str) -> int:
    """Estimate image tokens for Anthropic Claude models.

    Claude charges ~1 token per 4.7 pixels (after internal resize).
    Images are resized so the longer side fits within 1568px.
    """
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw))
    w, h = img.size

    if max(w, h) > 1568:
        scale = 1568 / max(w, h)
        w, h = int(w * scale), int(h * scale)

    pixels = w * h
    return max(1, pixels // 5)  # ~1 token per 4.7 pixels


def estimate_image_tokens_google(b64: str) -> int:
    """Estimate image tokens for Google Gemini models.

    Gemini charges 258 tokens per image regardless of size.
    """
    return 258


# Registry of image token estimators by provider
_IMAGE_ESTIMATORS = {
    "openai": estimate_image_tokens_openai,
    "openai-batched": estimate_image_tokens_openai,
    "openrouter": estimate_image_tokens_openai,  # conservative default
    "grok": estimate_image_tokens_openai,  # OpenAI-compatible
    "anthropic": estimate_image_tokens_anthropic,
    "google": estimate_image_tokens_google,
    "local": estimate_image_tokens_openai,
}


@dataclass
class ModelTokenEstimate:
    """Token estimate for a single model across all payloads."""

    model_name: str
    provider: str
    input_text_tokens: int = 0
    input_image_tokens: int = 0
    output_tokens: int = 0
    num_api_calls: int = 0

    @property
    def total_input_tokens(self) -> int:
        # input_text_tokens already includes image tokens
        return self.input_text_tokens

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.output_tokens


@dataclass
class DryRunReport:
    """Full dry-run report across all tasks and models."""

    task_reports: dict[int, list[ModelTokenEstimate]] = field(default_factory=dict)

    def add(self, task: int, estimate: ModelTokenEstimate) -> None:
        if task not in self.task_reports:
            self.task_reports[task] = []
        self.task_reports[task].append(estimate)
