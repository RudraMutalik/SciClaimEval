"""On-disk persistence for in-flight OpenAI Batch API jobs.

Each submitted batch gets one JSON file under
``<cache.dir>/openai_batches/<model_dir>/<batch_id>.json`` recording its
OpenAI identifiers, the mapping from request ``custom_id`` to the original
payload hash, and (once the batch completes) the parsed VLM responses.

The deterministic ``payload_hash`` keyed on prompt text + images + sampling
settings is what lets a re-run reattach to an in-flight batch instead of
re-submitting.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


TERMINAL_STATUSES: frozenset[str] = frozenset({
    "completed", "failed", "expired", "cancelled",
})


def payload_hash(
    text_prompt: str,
    images_b64: list[str],
    *,
    n: int,
    temperature: float,
    max_tokens: int,
    reasoning: bool,
    request_logprobs: bool = False,
) -> str:
    """SHA-256 over prompt content + sampling settings (16-char prefix).

    Sampling settings are included so a state file produced under different
    parameters never reattaches incorrectly.  ``request_logprobs`` is part of
    the key so a logprob-enabled batch never reattaches to a non-logprob one.
    """
    h = hashlib.sha256()
    h.update(text_prompt.encode("utf-8"))
    for img in images_b64:
        h.update(b"\x1e")  # record separator between fields
        h.update(img.encode("ascii"))
    h.update(b"\x1e")
    h.update(
        f"n={n};T={temperature};max={max_tokens};r={int(reasoning)};"
        f"lp={int(request_logprobs)}".encode("utf-8")
    )
    return h.hexdigest()[:16]


class BatchPayloadEntry(BaseModel):
    custom_id: str
    payload_hash: str


class BatchRequestCounts(BaseModel):
    total: int = 0
    completed: int = 0
    failed: int = 0


class BatchState(BaseModel):
    """Persisted state for a single OpenAI batch submission."""

    batch_id: str
    openai_input_file_id: str
    openai_output_file_id: str | None = None
    openai_error_file_id: str | None = None
    status: str = "validating"

    submitted_at: float
    completed_at: float | None = None

    model_name: str
    model_id: str
    reasoning: bool = False
    n_samples: int = 1
    temperature: float = 0.7
    max_tokens: int = 2048

    request_counts: BatchRequestCounts = Field(default_factory=BatchRequestCounts)
    payloads: list[BatchPayloadEntry] = Field(default_factory=list)
    # custom_id -> list of VLMResponse dicts (populated post-completion).
    responses: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def is_complete_with_responses(self) -> bool:
        return self.status == "completed" and bool(self.responses)


class BatchStateManager:
    """File-backed registry of submitted batches for one model."""

    def __init__(self, state_root: Path) -> None:
        self.state_root = Path(state_root)

    def _ensure_dir(self) -> None:
        self.state_root.mkdir(parents=True, exist_ok=True)

    def _path_for(self, batch_id: str) -> Path:
        safe = batch_id.replace("/", "_")
        return self.state_root / f"{safe}.json"

    def list_all(self) -> list[BatchState]:
        if not self.state_root.exists():
            return []
        out: list[BatchState] = []
        for p in sorted(self.state_root.glob("*.json")):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    out.append(BatchState(**json.load(f)))
            except Exception:
                # Skip corrupt / partial files; they'll be overwritten if relevant.
                continue
        return out

    def list_pending(self) -> list[BatchState]:
        return [s for s in self.list_all() if not s.is_terminal]

    def list_completed_with_responses(self) -> list[BatchState]:
        return [s for s in self.list_all() if s.is_complete_with_responses]

    def load(self, batch_id: str) -> BatchState | None:
        path = self._path_for(batch_id)
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return BatchState(**json.load(f))
        except Exception:
            return None

    def write(self, state: BatchState) -> None:
        """Atomic write: tmp file in same dir, then os.replace."""
        self._ensure_dir()
        path = self._path_for(state.batch_id)
        fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(self.state_root))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(state.model_dump(), f, ensure_ascii=False)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
