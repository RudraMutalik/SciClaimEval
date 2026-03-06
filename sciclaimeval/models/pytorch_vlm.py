"""In-process PyTorch VLM backend with persistent model and tensor parallelism.

Loads a HuggingFace vision-language model directly into GPU memory using
``transformers``.  When multiple GPUs are available the model is sharded
across them via ``device_map="auto"`` (which uses accelerate under the
hood for tensor-parallel-style distribution).

The model is loaded **once** and kept resident for the lifetime of the
process, so repeated ``query()`` calls skip the loading overhead.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import threading
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq

from ..data.types import VLMResponse
from .base import VLMBackend
from .parsing import parse_vlm_response

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singleton registry – keeps one loaded model per model_id so the same
# heavyweight weights are never duplicated inside a single process.
# ---------------------------------------------------------------------------
_loaded_models: dict[str, tuple[Any, Any]] = {}  # model_id -> (model, processor)
_load_lock = threading.Lock()


def _get_or_load_model(
    model_id: str,
    *,
    torch_dtype: str = "auto",
    device_map: str = "auto",
    trust_remote_code: bool = True,
    max_memory: dict[int, str] | None = None,
    attn_implementation: str | None = None,
) -> tuple[Any, Any]:
    """Return ``(model, processor)`` for *model_id*, loading only once."""
    if model_id in _loaded_models:
        logger.info("Reusing already-loaded model: %s", model_id)
        return _loaded_models[model_id]

    with _load_lock:
        # Double-check after acquiring lock
        if model_id in _loaded_models:
            return _loaded_models[model_id]

        logger.info("Loading model %s (this may take a while)…", model_id)

        # Resolve dtype
        dtype_map = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        resolved_dtype = dtype_map.get(torch_dtype, "auto")

        model_kwargs: dict[str, Any] = {
            "pretrained_model_name_or_path": model_id,
            "torch_dtype": resolved_dtype,
            "device_map": device_map,
            "trust_remote_code": trust_remote_code,
        }
        if max_memory is not None:
            model_kwargs["max_memory"] = max_memory
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        model = AutoModelForVision2Seq.from_pretrained(**model_kwargs)
        model.eval()

        processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )

        n_gpus = torch.cuda.device_count()
        logger.info(
            "Model %s loaded across %d GPU(s) with device_map=%r",
            model_id, n_gpus, device_map,
        )

        _loaded_models[model_id] = (model, processor)
        return model, processor


class PyTorchVLMBackend(VLMBackend):
    """Persistent in-process VLM backend powered by PyTorch + transformers.

    Configuration example (YAML)::

        models:
          - name: Qwen2.5-VL-7B
            provider: pytorch
            model_id: Qwen/Qwen2.5-VL-7B-Instruct
            pytorch:
              torch_dtype: bfloat16
              device_map: auto          # auto-shard across GPUs
              attn_implementation: flash_attention_2
    """

    def __init__(
        self,
        model_name: str,
        model_id: str,
        *,
        torch_dtype: str = "auto",
        device_map: str = "auto",
        trust_remote_code: bool = True,
        max_memory: dict[int, str] | None = None,
        attn_implementation: str | None = None,
        max_retries: int = 5,
        retry_base_delay: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name, model_id)
        self._torch_dtype = torch_dtype
        self._device_map = device_map
        self._trust_remote_code = trust_remote_code
        self._max_memory = max_memory
        self._attn_implementation = attn_implementation
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay

        # Eagerly load so any OOM / download errors surface at init time.
        self._model, self._processor = _get_or_load_model(
            model_id,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            max_memory=max_memory,
            attn_implementation=attn_implementation,
        )

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    async def query(
        self,
        text_prompt: str,
        images: list[str],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        n: int = 1,
    ) -> list[VLMResponse]:
        """Run inference *n* times and return parsed responses."""
        pil_images = [self._b64_to_pil(b) for b in images]

        results: list[VLMResponse] = []
        for _ in range(n):
            raw = await self._generate_once(
                text_prompt, pil_images,
                temperature=temperature,
                max_tokens=max_tokens,
            )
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
        return results

    # ------------------------------------------------------------------
    # Internal generation
    # ------------------------------------------------------------------

    async def _generate_once(
        self,
        text_prompt: str,
        pil_images: list[Image.Image],
        *,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Run a single generation, offloading the blocking work to a thread."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            self._generate_sync,
            text_prompt, pil_images, temperature, max_tokens,
        )

    def _generate_sync(
        self,
        text_prompt: str,
        pil_images: list[Image.Image],
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Synchronous generation on the loaded model."""
        # Build a chat-style message with image placeholders.
        # Most VL models (Qwen2-VL, LLaVA, InternVL, …) expect one
        # <image> placeholder per image in the user text.
        image_placeholders = "".join("<image>" for _ in pil_images)
        full_text = f"{image_placeholders}{text_prompt}"

        # The processor of chat-style models usually accepts a
        # ``messages`` list, but the most portable path is to feed
        # raw text + images through the processor directly.
        # We first try the chat template path, then fall back.
        try:
            inputs = self._prepare_chat_inputs(text_prompt, pil_images)
        except Exception:
            inputs = self._processor(
                text=full_text,
                images=pil_images if pil_images else None,
                return_tensors="pt",
                padding=True,
            )

        # Move tensors to the model's first device
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
        }
        if temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        # Decode only the newly-generated tokens
        input_len = inputs.get("input_ids", torch.tensor([])).shape[-1]
        generated_ids = output_ids[0][input_len:]
        text_out: str = self._processor.decode(
            generated_ids, skip_special_tokens=True
        )
        return text_out.strip()

    def _prepare_chat_inputs(
        self, text_prompt: str, pil_images: list[Image.Image]
    ) -> dict[str, Any]:
        """Try the chat-template path (Qwen2-VL, InternVL, etc.)."""
        content: list[dict[str, Any]] = []
        for img in pil_images:
            content.append({"type": "image", "image": img})
        content.append({"type": "text", "text": text_prompt})

        messages = [{"role": "user", "content": content}]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[text],
            images=pil_images if pil_images else None,
            return_tensors="pt",
            padding=True,
        )
        return inputs

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _b64_to_pil(b64: str) -> Image.Image:
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
