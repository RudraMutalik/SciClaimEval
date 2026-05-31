"""Google Gemini API backend."""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any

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


class GoogleBackend(VLMBackend):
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
        self._api_key = api_key
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        # Lazy import to avoid hard dependency
        from google import genai

        self._client = genai.Client(api_key=api_key)

    async def query(
        self,
        text_prompt: str,
        images: list[str],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        n: int = 1,
        on_sample_done: Any | None = None,
        request_logprobs: bool = False,  # no-op: Gemini does not expose token logprobs
    ) -> list[VLMResponse]:
        from google.genai import types as genai_types

        parts: list[Any] = []
        for img_b64 in images:
            img_bytes = base64.b64decode(img_b64)
            parts.append(
                genai_types.Part.from_bytes(data=img_bytes, mime_type="image/png")
            )
        parts.append(text_prompt)

        config = genai_types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        @retry(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(
                multiplier=self._retry_base_delay, min=1, max=60
            ),
            retry=retry_if_exception_type(Exception),
            reraise=True,
        )
        async def _single_call() -> VLMResponse:
            response = await asyncio.to_thread(
                self._client.models.generate_content,
                model=self.model_id,
                contents=parts,
                config=config,
            )
            raw = response.text or ""
            label, confidence, reasoning = parse_vlm_response(raw)
            return VLMResponse(
                model_name=self.model_name,
                predicted_label=label,
                confidence=confidence,
                reasoning=reasoning,
                raw_response=raw,
            )

        tasks = [_single_call() for _ in range(n)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        valid: list[VLMResponse] = []
        for r in results:
            if isinstance(r, VLMResponse):
                valid.append(r)
                if on_sample_done:
                    on_sample_done()
            else:
                logger.warning("Google call failed: %s", r)
        return valid

