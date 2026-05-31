"""Ollama VLM backend using the OpenAI-compatible API."""

from __future__ import annotations

import logging
from typing import Any

from openai import AsyncOpenAI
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


class OllamaBackend(VLMBackend):
    """Connects to an existing Ollama server via its OpenAI-compatible
    API endpoint.  The server should already be running, e.g.::

        ollama serve            # default: 127.0.0.1:11434

    Configure the host/port in your YAML config::

        models:
          - name: "llava"
            provider: "ollama"
            model_id: "llava"
            ollama:
              host: "192.168.1.50"
              port: 11434
    """

    def __init__(
        self,
        model_name: str,
        model_id: str,
        *,
        host: str = "127.0.0.1",
        port: int = 11434,
        max_retries: int = 5,
        retry_base_delay: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, model_id)
        base_url = f"http://{host}:{port}/v1"
        self._client = AsyncOpenAI(base_url=base_url, api_key="ollama")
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
        request_logprobs: bool = False,  # no-op: Ollama's OpenAI-compat layer ignores logprobs for vision models
    ) -> list[VLMResponse]:
        content: list[dict[str, Any]] = []
        for img_b64 in images:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{img_b64}",
                    },
                }
            )
        content.append({"type": "text", "text": text_prompt})

        messages = [{"role": "user", "content": content}]

        @retry(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(
                multiplier=self._retry_base_delay, min=1, max=60
            ),
            retry=retry_if_exception_type(Exception),
            reraise=True,
        )
        async def _call() -> Any:
            return await self._client.chat.completions.create(
                model=self.model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                n=n,
            )

        response = await _call()

        results: list[VLMResponse] = []
        for choice in response.choices or []:
            raw = choice.message.content or ""
            label, confidence, reasoning = parse_vlm_response(raw)
            results.append(
                VLMResponse(
                    model_name=self.model_name,
                    predicted_label=label,
                    confidence=confidence,
                    reasoning=reasoning,
                    raw_response=raw,
                )
            )
            if on_sample_done:
                on_sample_done()
        return results
