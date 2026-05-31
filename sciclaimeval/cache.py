"""Disk cache for VLM responses, keyed by model + prompt content."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

from .data.types import VLMResponse

logger = logging.getLogger(__name__)


def _prompt_hash(text_prompt: str, images_b64: list[str]) -> str:
    """Deterministic hash of the full prompt content (text + images)."""
    h = hashlib.sha256()
    h.update(text_prompt.encode("utf-8"))
    for img in images_b64:
        h.update(img.encode("ascii"))
    return h.hexdigest()[:12]


def _model_dir_name(model_name: str, provider: str, model_id: str) -> str:
    """Filesystem-safe directory name for a model backend."""
    safe = re.sub(r"[^\w\-.]", "_", f"{model_name}__{provider}__{model_id}")
    return safe


class ResultCache:
    """Per-model, per-prompt disk cache for VLM responses.

    Layout::

        <cache_root>/
          task1/
            <model_dir>/
              <claim_id>_<prompt_hash>.json
          task2/
            ...

    Each JSON file stores a list of serialised ``VLMResponse`` dicts.
    """

    def __init__(self, cache_dir: str | Path, *, enabled: bool = True) -> None:
        self.root = Path(cache_dir)
        self.enabled = enabled

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def lookup(
        self,
        *,
        task: int,
        model_name: str,
        provider: str,
        model_id: str,
        claim_id: str,
        text_prompt: str,
        images_b64: list[str],
        with_logprobs: bool = False,
    ) -> list[VLMResponse] | None:
        """Return cached responses or ``None`` on miss.

        ``with_logprobs`` partitions the cache so that logprob-enabled runs
        do not collide with prior non-logprob entries (and vice versa).
        """
        if not self.enabled:
            return None
        path = self._path(task, model_name, provider, model_id, claim_id, text_prompt, images_b64, with_logprobs)
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                entries = json.load(f)
            responses = [VLMResponse(**e) for e in entries]
            logger.debug("Cache hit: %s (%d responses)", path.name, len(responses))
            return responses
        except Exception:
            logger.warning("Corrupt cache file %s — ignoring", path, exc_info=True)
            return None

    def store(
        self,
        *,
        task: int,
        model_name: str,
        provider: str,
        model_id: str,
        claim_id: str,
        text_prompt: str,
        images_b64: list[str],
        responses: list[VLMResponse],
        with_logprobs: bool = False,
    ) -> None:
        """Write (or overwrite) cached responses for a prompt."""
        if not self.enabled:
            return
        path = self._path(task, model_name, provider, model_id, claim_id, text_prompt, images_b64, with_logprobs)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [r.model_dump() for r in responses]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        logger.debug("Cache store: %s (%d responses)", path.name, len(responses))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _path(
        self,
        task: int,
        model_name: str,
        provider: str,
        model_id: str,
        claim_id: str,
        text_prompt: str,
        images_b64: list[str],
        with_logprobs: bool = False,
    ) -> Path:
        ph = _prompt_hash(text_prompt, images_b64)
        model_dir = _model_dir_name(model_name, provider, model_id)
        # claim_id may contain characters unsafe for filenames
        safe_id = re.sub(r"[^\w\-.]", "_", claim_id)
        suffix = "_lp" if with_logprobs else ""
        return self.root / f"task{task}" / model_dir / f"{safe_id}_{ph}{suffix}.json"
