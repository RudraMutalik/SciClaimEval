"""In-process PyTorch VLM backend with persistent model and tensor parallelism.

Loads a HuggingFace vision-language model directly into GPU memory using
``transformers``.  When multiple GPUs are available the model is sharded
across them via ``device_map="auto"`` (which uses accelerate under the
hood for tensor-parallel-style distribution).

The model is loaded **once** and kept resident for the lifetime of the
process, so repeated ``query()`` calls skip the loading overhead.

A single-threaded executor and an asyncio lock ensure only one
``model.generate()`` call runs at a time, preventing CUDA contention
and thread-pool deadlocks.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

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

# Single-worker executor shared by all PyTorch backends so that only one
# generate() call occupies the GPU at any time.
_gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pytorch-vlm")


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

        model = AutoModelForImageTextToText.from_pretrained(**model_kwargs)
        model.eval()

        processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )
        # Decoder-only models require left-padding for correct batched generation.
        if hasattr(processor, "tokenizer"):
            processor.tokenizer.padding_side = "left"
        elif hasattr(processor, "padding_side"):
            processor.padding_side = "left"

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

    # Class-level lock: only one generate() at a time across all instances.
    _generate_lock: asyncio.Lock | None = None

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
        self._total_generated = 0

        # Eagerly load so any OOM / download errors surface at init time.
        self._model, self._processor = _get_or_load_model(
            model_id,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            max_memory=max_memory,
            attn_implementation=attn_implementation,
        )

    @classmethod
    def _get_lock(cls) -> asyncio.Lock:
        """Lazily create the lock inside the running event loop."""
        if cls._generate_lock is None:
            cls._generate_lock = asyncio.Lock()
        return cls._generate_lock

    @property
    def supports_batching(self) -> bool:
        """PyTorch backends support true batched inference."""
        return True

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
        on_sample_done: Callable[[], None] | None = None,
        request_logprobs: bool = False,  # no-op: PyTorch backend logprob extraction is deferred
    ) -> list[VLMResponse]:
        """Run inference *n* times and return parsed responses."""
        pil_images = [self._b64_to_pil(b) for b in images]

        results: list[VLMResponse] = []
        for sample_i in range(n):
            try:
                raw = await self._generate_once(
                    text_prompt, pil_images,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception:
                logger.error(
                    "[%s] Generation failed (sample %d/%d)",
                    self.model_name, sample_i + 1, n,
                    exc_info=True,
                )
                if on_sample_done:
                    on_sample_done()
                continue

            self._total_generated += 1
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

            if n > 1:
                logger.debug(
                    "[%s] sample %d/%d done (total generations: %d)",
                    self.model_name, sample_i + 1, n, self._total_generated,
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
        """Run a single generation, serialised through _generate_lock."""
        lock = self._get_lock()
        async with lock:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                _gpu_executor,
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
        t0 = time.perf_counter()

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

        elapsed = time.perf_counter() - t0
        n_tokens = len(generated_ids)
        logger.info(
            "[%s] Generated %d tokens in %.1fs (%.1f tok/s)",
            self.model_id, n_tokens, elapsed,
            n_tokens / elapsed if elapsed > 0 else 0,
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
    # Batched query
    # ------------------------------------------------------------------

    async def query_batch(
        self,
        prompts: list[tuple[str, list[str]]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        n: int = 1,
        on_sample_done: Callable[[], None] | None = None,
        request_logprobs: bool = False,  # no-op: PyTorch backend logprob extraction is deferred
    ) -> list[list[VLMResponse]]:
        """Batched generation — one ``model.generate()`` call per batch."""
        batch_pil = [
            [self._b64_to_pil(b) for b in imgs] for _, imgs in prompts
        ]
        batch_texts = [text for text, _ in prompts]

        all_results: list[list[VLMResponse]] = [[] for _ in prompts]
        for sample_i in range(n):
            try:
                raw_outputs = await self._generate_batch(
                    batch_texts, batch_pil,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception:
                logger.error(
                    "[%s] Batch generation failed (sample %d/%d)",
                    self.model_name, sample_i + 1, n,
                    exc_info=True,
                )
                if on_sample_done:
                    for _ in prompts:
                        on_sample_done()
                continue

            for i, raw in enumerate(raw_outputs):
                self._total_generated += 1
                label, confidence, reasoning = parse_vlm_response(raw)
                all_results[i].append(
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

        return all_results

    # ------------------------------------------------------------------
    # Internal batched generation
    # ------------------------------------------------------------------

    async def _generate_batch(
        self,
        text_prompts: list[str],
        batch_pil_images: list[list[Image.Image]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> list[str]:
        """Run a batched generation, serialised through _generate_lock."""
        lock = self._get_lock()
        async with lock:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                _gpu_executor,
                self._generate_batch_sync,
                text_prompts, batch_pil_images, temperature, max_tokens,
            )

    def _generate_batch_sync(
        self,
        text_prompts: list[str],
        batch_pil_images: list[list[Image.Image]],
        temperature: float,
        max_tokens: int,
    ) -> list[str]:
        """Synchronous batched generation on the loaded model."""
        t0 = time.perf_counter()
        batch_size = len(text_prompts)

        # Build per-example inputs via the chat template path, falling
        # back to raw text+image placeholders.
        formatted_texts: list[str] = []
        all_images: list[Image.Image] = []
        for text, pil_images in zip(text_prompts, batch_pil_images):
            try:
                content: list[dict[str, Any]] = []
                for img in pil_images:
                    content.append({"type": "image", "image": img})
                content.append({"type": "text", "text": text})
                messages = [{"role": "user", "content": content}]
                formatted = self._processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                image_placeholders = "".join("<image>" for _ in pil_images)
                formatted = f"{image_placeholders}{text}"
            formatted_texts.append(formatted)
            all_images.extend(pil_images)

        inputs = self._processor(
            text=formatted_texts,
            images=all_images if all_images else None,
            return_tensors="pt",
            padding=True,
        )

        device = next(self._model.parameters()).device
        inputs = {
            k: v.to(device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_tokens}
        if temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        # Decode each sequence, stripping the shared input-length prefix
        input_len = inputs.get("input_ids", torch.tensor([])).shape[-1]
        results: list[str] = []
        total_tokens = 0
        for i in range(batch_size):
            gen_ids = output_ids[i][input_len:]
            total_tokens += len(gen_ids)
            text_out: str = self._processor.decode(
                gen_ids, skip_special_tokens=True
            )
            results.append(text_out.strip())

        elapsed = time.perf_counter() - t0
        logger.info(
            "[%s] Batch of %d: generated %d tokens in %.1fs (%.1f tok/s)",
            self.model_id, batch_size, total_tokens, elapsed,
            total_tokens / elapsed if elapsed > 0 else 0,
        )

        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _b64_to_pil(b64: str) -> Image.Image:
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
