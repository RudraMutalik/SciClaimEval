"""Anthropic API backend (Claude 4 Sonnet, etc.)."""

from __future__ import annotations

import logging
from typing import Any

from anthropic import AsyncAnthropic
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from ..data.types import VLMResponse
from .base import VLMBackend
from .parsing import parse_vlm_response

logger = logging.getLogger(__name__)


class AnthropicBackend(VLMBackend):
    def __init__(
        self,
        model_name: str,
        model_id: str,
        api_key: str,
        *,
        max_retries: int = 5,
        retry_base_delay: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, model_id)
        self._client = AsyncAnthropic(api_key=api_key)
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay

    async def query(
        self,
        text_prompt: str,
        images: list[str],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        n: int = 1,
        on_sample_done: Any | None = None,
        request_logprobs: bool = False,  # no-op: Anthropic does not expose token logprobs
    ) -> list[VLMResponse]:
        # Anthropic doesn't support n>1 natively; we issue parallel calls
        content: list[dict[str, Any]] = []
        for img_b64 in images:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": img_b64,
                    },
                }
            )
        content.append({"type": "text", "text": text_prompt})

        @retry(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(
                multiplier=self._retry_base_delay, min=1, max=60
            ),
            retry=retry_if_exception_type(Exception),
            reraise=True,
        )
        async def _single_call() -> VLMResponse:
            response = await self._client.messages.create(
                model=self.model_id,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": content}],
            )
            raw = ""
            for block in response.content:
                if hasattr(block, "text"):
                    raw += block.text
            label, confidence, reasoning = parse_vlm_response(raw)
            return VLMResponse(
                model_name=self.model_name,
                predicted_label=label,
                confidence=confidence,
                reasoning=reasoning,
                raw_response=raw,
            )

        import asyncio

        tasks = [_single_call() for _ in range(n)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        valid: list[VLMResponse] = []
        for r in results:
            if isinstance(r, VLMResponse):
                valid.append(r)
                if on_sample_done:
                    on_sample_done()
            else:
                logger.warning("Anthropic call failed: %s", r)
        return valid

