"""Context routing: decide what context to include based on use_context field,
and perform simple retrieval from full paper text when needed."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from ..data.types import Claim, ContextUsage

logger = logging.getLogger(__name__)


class ContextRouter:
    """Selects and prepares the appropriate context string for a claim
    based on the ``use_context`` field.

    - ``no``  → returns empty string (claim + evidence suffice)
    - ``yes`` → returns the ``context`` field directly
    - ``other sources`` → retrieves the most relevant paragraphs from
      the full paper JSON
    """

    def __init__(self, top_k: int = 3) -> None:
        self.top_k = top_k
        self._paper_cache: dict[str, list[str]] = {}

    def get_context(self, claim: Claim) -> str:
        """Return the context string appropriate for this claim."""
        usage = claim.use_context
        if usage == ContextUsage.NO:
            return ""
        if usage == ContextUsage.YES:
            return claim.context
        # other sources → retrieve from full paper
        return self._retrieve_from_paper(claim)

    # ------------------------------------------------------------------
    # Paper retrieval (lightweight keyword overlap)
    # ------------------------------------------------------------------

    def _retrieve_from_paper(self, claim: Claim) -> str:
        """Retrieve the top-k most relevant paragraphs from the paper JSON."""
        if not claim.resolved_paper_path or not claim.resolved_paper_path.exists():
            logger.debug(
                "Paper path not available for %s, falling back to context field",
                claim.claim_id,
            )
            return claim.context

        paragraphs = self._load_paper_paragraphs(claim.resolved_paper_path)
        if not paragraphs:
            return claim.context

        # Simple keyword overlap scoring
        claim_tokens = self._tokenize(claim.claim)
        scored = []
        for para in paragraphs:
            para_tokens = self._tokenize(para)
            if not para_tokens:
                continue
            overlap = len(claim_tokens & para_tokens)
            score = overlap / max(len(claim_tokens), 1)
            scored.append((score, para))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = [para for _, para in scored[: self.top_k] if _]
        if not top:
            return claim.context

        result = "\n\n".join(top)
        # Prepend the short context too if available
        if claim.context:
            result = claim.context + "\n\n---\nRelevant paper excerpts:\n" + result
        return result

    def _load_paper_paragraphs(self, path: Path) -> list[str]:
        key = str(path)
        if key in self._paper_cache:
            return self._paper_cache[key]

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            logger.warning("Could not read paper JSON: %s", path, exc_info=True)
            self._paper_cache[key] = []
            return []

        paragraphs = self._extract_paragraphs(data)
        self._paper_cache[key] = paragraphs
        return paragraphs

    @staticmethod
    def _extract_paragraphs(data: dict | list | str) -> list[str]:
        """Recursively extract text paragraphs from the paper JSON."""
        texts: list[str] = []

        def _walk(obj: dict | list | str) -> None:
            if isinstance(obj, str):
                stripped = obj.strip()
                if len(stripped) > 40:
                    texts.append(stripped)
            elif isinstance(obj, list):
                for item in obj:
                    _walk(item)
            elif isinstance(obj, dict):
                # Prefer "text" or "content" keys
                for key in ("text", "content", "paragraph", "abstract", "body"):
                    if key in obj:
                        _walk(obj[key])
                for key, val in obj.items():
                    if key not in ("text", "content", "paragraph", "abstract", "body"):
                        _walk(val)

        _walk(data)
        return texts

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        """Simple whitespace + lowercase tokenization."""
        return set(re.findall(r"[a-z0-9]+", text.lower()))
