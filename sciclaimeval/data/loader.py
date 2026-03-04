"""Data loading from HuggingFace dataset or local JSON files."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ..config import Config
from .types import Claim

logger = logging.getLogger(__name__)


class DataLoader:
    """Loads SciClaimEval data for both subtasks."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.data_root = Path(config.data.data_dir).resolve()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_task1(self, json_path: str | Path | None = None) -> list[Claim]:
        """Load Subtask 1 claims from a JSON file.

        If *json_path* is None, attempts to locate the canonical file
        inside ``data_root`` based on the configured split.
        """
        path = self._resolve_json(json_path, task=1)
        raw = self._read_json(path)
        claims = [self._parse_claim(entry) for entry in raw]
        if self.config.data.limit:
            claims = claims[: self.config.data.limit]
            logger.info("Limited to %d claims (--limit %d)", len(claims), self.config.data.limit)
        logger.info("Loaded %d claims for Task 1 from %s", len(claims), path)
        return claims

    def load_task2(self, json_path: str | Path | None = None) -> list[Claim]:
        """Load Subtask 2 claims from a JSON file."""
        path = self._resolve_json(json_path, task=2)
        raw = self._read_json(path)
        claims = [self._parse_claim(entry, task2=True) for entry in raw]
        if self.config.data.limit:
            claims = claims[: self.config.data.limit]
            logger.info("Limited to %d samples (--limit %d)", len(claims), self.config.data.limit)
        logger.info("Loaded %d claims for Task 2 from %s", len(claims), path)
        return claims

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _resolve_json(self, explicit: str | Path | None, task: int) -> Path:
        if explicit is not None:
            return Path(explicit).resolve()
        split = self.config.data.split
        # HuggingFace layout:     data/dev_task{N}_release.json
        # GitHub test layout:     data/task{N}_test_input.json
        candidates = [
            # Primary: HF dataset convention
            self.data_root / f"dev_task{task}_release.json",
            self.data_root / "data" / f"dev_task{task}_release.json",
            # Test set from GitHub
            self.data_root / f"task{task}_test_input.json",
            self.data_root / "data" / f"task{task}_test_input.json",
            # Fallback: user-renamed files
            self.data_root / f"task{task}_{split}.json",
        ]
        # If split is "test", prefer test input files
        if split == "test":
            candidates = [
                self.data_root / f"task{task}_test_input.json",
                self.data_root / "data" / f"task{task}_test_input.json",
                self.data_root / f"test_task{task}_release.json",
                self.data_root / "data" / f"test_task{task}_release.json",
                self.data_root / f"task{task}_test.json",
            ]
        for c in candidates:
            if c.exists():
                return c
        raise FileNotFoundError(
            f"Could not find Task {task} JSON in {self.data_root}. "
            f"Tried: {[str(c) for c in candidates]}. "
            "Pass an explicit path or check data.data_dir in config."
        )

    @staticmethod
    def _read_json(path: Path) -> list[dict[str, Any]]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON array in {path}")
        return data

    def _parse_claim(self, entry: dict[str, Any], task2: bool = False) -> Claim:
        claim = Claim(
            paper_id=entry.get("paper_id", ""),
            claim_id=entry.get("claim_id", ""),
            claim=entry.get("claim", ""),
            label=entry.get("label"),
            caption=entry.get("caption", ""),
            evi_type=entry.get("evi_type", "table"),
            evi_path=entry.get("evi_path", ""),
            evi_path_original=entry.get("evi_path_original"),
            context=entry.get("context", ""),
            domain=entry.get("domain", ""),
            use_context=entry.get("use_context", "no"),
            operation=entry.get("operation", ""),
            detail_others=entry.get("detail_others", ""),
            paper_path=entry.get("paper_path", ""),
            claim_id_pair=entry.get("claim_id_pair", ""),
            # Task 2 specific fields
            sample_id=entry.get("sample_id"),
            question=entry.get("question"),
            evidence_id_1=entry.get("evidence_id_1"),
            evidence_id_2=entry.get("evidence_id_2"),
        )
        # Resolve file paths relative to data_root
        if claim.evi_path:
            claim.resolved_evi_path = self._resolve_path(claim.evi_path)
        if claim.evi_path_original:
            claim.resolved_evi_path_original = self._resolve_path(
                claim.evi_path_original
            )
        if claim.paper_path:
            claim.resolved_paper_path = self._resolve_path(claim.paper_path)
        if task2:
            if claim.evidence_id_1:
                claim.resolved_evi_1_path = self._resolve_path(claim.evidence_id_1)
            if claim.evidence_id_2:
                claim.resolved_evi_2_path = self._resolve_path(claim.evidence_id_2)
        return claim

    def _resolve_path(self, rel: str) -> Path | None:
        if not rel:
            return None
        p = self.data_root / rel
        if not p.exists():
            logger.debug("Path does not exist: %s", p)
        return p
