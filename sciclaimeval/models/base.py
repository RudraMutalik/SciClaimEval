"""Abstract base class for Vision-Language Model backends."""

from __future__ import annotations

import base64
import io
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from ..data.types import VLMResponse


class VLMBackend(ABC):
    """Interface that every model backend must implement."""

    # Backends that can return per-token logprobs at the answer position
    # (currently the OpenAI Chat Completions family + vLLM via its
    # OpenAI-compatible endpoint) override this to True.
    supports_logprobs: bool = False

    def __init__(self, model_name: str, model_id: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.model_id = model_id

    @abstractmethod
    async def query(
        self,
        text_prompt: str,
        images: list[str],  # list of base64-encoded PNGs
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        n: int = 1,
        on_sample_done: Callable[[], None] | None = None,
        request_logprobs: bool = False,
    ) -> list[VLMResponse]:
        """Send a multimodal prompt and return *n* responses.

        Parameters
        ----------
        text_prompt : str
            The full text prompt (system + user combined by caller).
        images : list[str]
            Base64-encoded PNG images to include in the message.
        temperature : float
            Sampling temperature.
        max_tokens : int
            Max generation tokens.
        n : int
            Number of independent completions to request.
        on_sample_done : callable, optional
            Called after each individual sample completes, useful for
            progress reporting.
        request_logprobs : bool
            If True and ``supports_logprobs`` is set, the backend should
            request token logprobs and populate ``VLMResponse.token_logprobs``
            on each response. Backends without logprob support accept this
            kwarg as a no-op.

        Returns
        -------
        list[VLMResponse]
            One ``VLMResponse`` per completion.
        """
        ...

    async def query_batch(
        self,
        prompts: list[tuple[str, list[str]]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        n: int = 1,
        on_sample_done: Callable[[], None] | None = None,
        request_logprobs: bool = False,
    ) -> list[list[VLMResponse]]:
        """Batched inference over multiple prompts.

        Parameters
        ----------
        prompts : list[tuple[str, list[str]]]
            Each element is ``(text_prompt, images_b64)``.
        temperature, max_tokens, n, on_sample_done, request_logprobs :
            Same semantics as :meth:`query`.

        Returns
        -------
        list[list[VLMResponse]]
            One inner list of *n* ``VLMResponse`` objects per prompt.

        The default implementation calls :meth:`query` sequentially.
        Backends that benefit from true batching (e.g. PyTorch) should
        override this method.
        """
        results: list[list[VLMResponse]] = []
        for text, imgs in prompts:
            resp = await self.query(
                text, imgs,
                temperature=temperature,
                max_tokens=max_tokens,
                n=n,
                on_sample_done=on_sample_done,
                request_logprobs=request_logprobs,
            )
            results.append(resp)
        return results

    @property
    def supports_batching(self) -> bool:
        """Return True if this backend efficiently supports batched inference."""
        return False

    @property
    def preferred_batch_size(self) -> int | None:
        """Override the pipeline's `inference.batch_size` for this backend.

        ``None`` (default) means the pipeline should use its configured
        batch size.  A positive integer forces that chunk size — e.g. the
        OpenAI batched backend returns ``sys.maxsize`` so the pipeline hands
        it every uncached payload in one ``query_batch`` call, allowing
        maximum packing under the Batch API's 200 MB / 50K-request caps.
        """
        return None

    # ------------------------------------------------------------------
    # Utility helpers available to all backends
    # ------------------------------------------------------------------

    @staticmethod
    def load_image_b64(path: Path | str) -> str:
        """Load an image file and return its base64 representation."""
        path = Path(path)
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")

    @staticmethod
    def resize_image_b64(
        b64: str, max_side: int = 1536
    ) -> str:
        """Resize a base64 image so its longest side ≤ max_side."""
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        if max(w, h) <= max_side:
            return b64
        scale = max_side / max(w, h)
        new_size = (int(w * scale), int(h * scale))
        img = img.resize(new_size, Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    @staticmethod
    def load_and_fit_image_b64(
        path: Path | str,
        *,
        max_side: int = 4096,
        max_bytes: int = 4 * 1024 * 1024,
    ) -> str:
        """Load an image, resize if needed to fit within dimension and size limits.

        Progressively shrinks the image until the base64-encoded PNG is
        under *max_bytes* (default 4 MB, safe for Claude / OpenAI / Gemini).
        """
        path = Path(path)
        img = Image.open(path).convert("RGB")
        w, h = img.size

        # Step 1: enforce max dimension
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            img = img.resize(
                (int(w * scale), int(h * scale)), Image.LANCZOS
            )

        # Step 2: try PNG first
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        if len(buf.getvalue()) <= max_bytes:
            return base64.b64encode(buf.getvalue()).decode("ascii")

        # Step 3: progressively shrink until under budget
        current = img
        for shrink in (0.75, 0.5, 0.35, 0.25):
            new_size = (int(img.size[0] * shrink), int(img.size[1] * shrink))
            current = img.resize(new_size, Image.LANCZOS)
            buf = io.BytesIO()
            current.save(buf, format="PNG")
            if len(buf.getvalue()) <= max_bytes:
                return base64.b64encode(buf.getvalue()).decode("ascii")

        # Last resort: return whatever we have
        return base64.b64encode(buf.getvalue()).decode("ascii")
