"""OpenAI API backend (GPT-4o, o4-mini, etc.) with rate-limit awareness."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from .parsing import extract_verdict_logprobs, parse_vlm_response
from .rate_limiter import AsyncRateLimiter

from openai import AsyncOpenAI, RateLimitError, APIStatusError

from ..data.types import VLMResponse
from .base import VLMBackend

logger = logging.getLogger(__name__)


class OpenAIBackend(VLMBackend):
    def __init__(
        self,
        model_name: str,
        model_id: str,
        api_key: str,
        *,
        base_url: str | None = None,
        max_retries: int = 5,
        retry_base_delay: float = 1.0,
        rate_limiter: AsyncRateLimiter | None = None,
        reasoning: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, model_id)
        client_kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = AsyncOpenAI(**client_kwargs)
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._rate_limiter = rate_limiter
        self._reasoning = reasoning

    @property
    def supports_logprobs(self) -> bool:
        # Reasoning models (o-series, gpt-5.x reasoning variants) reject
        # logprobs *and* non-default temperature, so the whole logprob path
        # must be skipped for them.
        return not self._reasoning

    async def _single_api_call(
        self,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        request_logprobs: bool = False,
    ) -> Any:
        """Make a single API call with rate limiting and 429 retry."""
        for attempt in range(self._max_retries):
            if self._rate_limiter:
                await self._rate_limiter.acquire()
            try:
                api_kwargs: dict[str, Any] = {
                    "model": self.model_id,
                    "messages": messages,
                    "max_completion_tokens": max_tokens,
                    "n": 1,
                }
                if not self._reasoning:
                    api_kwargs["temperature"] = temperature
                # Reasoning models reject logprobs; only request them otherwise.
                if request_logprobs and not self._reasoning:
                    api_kwargs["logprobs"] = True
                    api_kwargs["top_logprobs"] = 5
                return await self._client.chat.completions.create(**api_kwargs)
            except RateLimitError as e:
                reset_ms = self._extract_reset_ms(e)
                if self._rate_limiter:
                    await self._rate_limiter.wait_until_reset(reset_ms)
                else:
                    await asyncio.sleep(min(60, 2 ** attempt * self._retry_base_delay))
                if attempt == self._max_retries - 1:
                    raise
            except APIStatusError as e:
                if e.status_code == 402:
                    raise
                wait = min(60, 2 ** attempt * self._retry_base_delay)
                logger.warning(
                    "%s: API error %s (attempt %d/%d), retrying in %.1fs",
                    self.model_name, e.status_code, attempt + 1,
                    self._max_retries, wait,
                )
                await asyncio.sleep(wait)
                if attempt == self._max_retries - 1:
                    raise
            except Exception:
                wait = min(60, 2 ** attempt * self._retry_base_delay)
                await asyncio.sleep(wait)
                if attempt == self._max_retries - 1:
                    raise

    async def query(
        self,
        text_prompt: str,
        images: list[str],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        n: int = 1,
        on_sample_done: Any | None = None,
        request_logprobs: bool = False,
    ) -> list[VLMResponse]:
        content: list[dict[str, Any]] = []
        for img_b64 in images:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_b64}",
                        "detail": "high",
                    },
                }
            )
        content.append({"type": "text", "text": text_prompt})
        messages = [{"role": "user", "content": content}]

        # Issue n separate calls (OpenRouter free tier doesn't support n>1)
        results: list[VLMResponse] = []
        for _ in range(n):
            response = await self._single_api_call(
                messages, temperature, max_tokens,
                request_logprobs=request_logprobs,
            )
            for choice in response.choices or []:
                raw = choice.message.content or ""
                label, confidence, reasoning = parse_vlm_response(raw)
                token_logprobs = None
                if request_logprobs:
                    lp = getattr(choice, "logprobs", None)
                    content_items = getattr(lp, "content", None) if lp else None
                    token_logprobs = extract_verdict_logprobs(content_items)
                results.append(
                    VLMResponse(
                        model_name=self.model_name,
                        predicted_label=label,
                        confidence=confidence,
                        reasoning=reasoning,
                        raw_response=raw,
                        token_logprobs=token_logprobs,
                    )
                )
            if on_sample_done:
                on_sample_done()
        return results

    @staticmethod
    def _extract_reset_ms(err: RateLimitError) -> int | None:
        """Try to extract X-RateLimit-Reset from the error response."""
        try:
            body = err.response.json() if err.response else {}
            metadata = body.get("error", {}).get("metadata", {})
            headers = metadata.get("headers", {})
            reset = headers.get("X-RateLimit-Reset")
            if reset is not None:
                return int(reset)
        except Exception:
            pass
        return None

