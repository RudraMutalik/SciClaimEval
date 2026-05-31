"""Shared VLM response parsing logic."""

from __future__ import annotations

import math
import re
from typing import Any


def _lp_get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either an SDK pydantic-ish object or a raw dict.

    The OpenAI SDK returns objects; the Batch API returns raw JSON dicts.
    """
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def extract_verdict_logprobs(
    logprobs_content: list[Any] | None,
) -> dict[str, float] | None:
    """Locate the answer-position token in a Chat Completions ``logprobs.content``
    list and return per-label logprobs renormalized over Supported/Refuted.

    Returns ``{"lp_supported", "lp_refuted", "p_supported"}`` or ``None`` if
    the answer position cannot be located (no ``sup``/``ref`` token found,
    or neither label appears in any ``top_logprobs`` entry).

    The Task-1 verifier prompt ends with ``Answer: Supported`` or
    ``Answer: Refuted``; scanning backwards finds the verdict token even when
    Markdown bolding or chain-of-thought reasoning precedes it.  Token-split
    vocabularies (``["Sup", "ported"]``) are handled because we match by
    prefix on the stripped, lowercased token.
    """
    if not logprobs_content:
        return None

    def _norm(tok: str | None) -> str:
        if not tok:
            return ""
        return tok.strip(" \t\n\r*_`#:.").lower()

    # Scan from the end backwards to find the answer-position token.
    answer_top = None
    for entry in reversed(logprobs_content):
        tok = _norm(_lp_get(entry, "token"))
        if tok.startswith("sup") or tok.startswith("ref"):
            answer_top = _lp_get(entry, "top_logprobs") or []
            break

    if answer_top is None:
        return None

    lp_sup: float | None = None
    lp_ref: float | None = None
    for cand in answer_top:
        ctok = _norm(_lp_get(cand, "token"))
        lp = _lp_get(cand, "logprob")
        if lp is None:
            continue
        if ctok.startswith("sup") and (lp_sup is None or lp > lp_sup):
            lp_sup = float(lp)
        elif ctok.startswith("ref") and (lp_ref is None or lp > lp_ref):
            lp_ref = float(lp)

    if lp_sup is None and lp_ref is None:
        return None

    FLOOR = math.log(1e-6)
    if lp_sup is None:
        lp_sup = FLOOR
    if lp_ref is None:
        lp_ref = FLOOR

    # Renormalize over {Supported, Refuted} via numerically-stable softmax.
    m = max(lp_sup, lp_ref)
    e_s = math.exp(lp_sup - m)
    e_r = math.exp(lp_ref - m)
    p_sup = e_s / (e_s + e_r)

    return {
        "lp_supported": lp_sup,
        "lp_refuted": lp_ref,
        "p_supported": p_sup,
    }


def parse_vlm_response(raw: str) -> tuple[str, float | None, str]:
    """Extract (predicted_label, confidence, reasoning) from raw VLM text.

    Handles both Task 1 labels (Supported/Refuted) and Task 2 labels
    (evidence_id_1/evidence_id_2).
    """
    text = raw.strip()
    label = ""
    confidence = None

    # 1. Try JSON-like response
    json_match = re.search(r'"pred_label"\s*:\s*"([^"]+)"', text)
    if json_match:
        label = json_match.group(1)
        conf_match = re.search(r'"confidence"\s*:\s*([\d.]+)', text)
        if conf_match:
            confidence = float(conf_match.group(1))
        return label, confidence, text

    # 2. Try structured "Answer:" line (our prompt format)
    answer_match = re.search(
        r"\*?\*?Answer\s*:\s*(.+?)(?:\*?\*?)?$", text, re.MULTILINE | re.IGNORECASE
    )
    if answer_match:
        answer_text = answer_match.group(1).strip().lower()
        if "evidence_id_1" in answer_text:
            label = "evidence_id_1"
        elif "evidence_id_2" in answer_text:
            label = "evidence_id_2"
        elif "refuted" in answer_text:
            label = "Refuted"
        elif "supported" in answer_text:
            label = "Supported"
        if label:
            return label, confidence, text

    # 3. Unambiguous mention
    text_lower = text.lower()
    if "evidence_id_1" in text_lower and "evidence_id_2" not in text_lower:
        return "evidence_id_1", confidence, text
    if "evidence_id_2" in text_lower and "evidence_id_1" not in text_lower:
        return "evidence_id_2", confidence, text
    if "refuted" in text_lower and "supported" not in text_lower:
        return "Refuted", confidence, text
    if "supported" in text_lower and "refuted" not in text_lower:
        return "Supported", confidence, text

    # 4. Last-occurrence heuristic (after CoT reasoning, the final mention
    #    is most likely the verdict)
    positions = {
        "Supported": text_lower.rfind("supported"),
        "Refuted": text_lower.rfind("refuted"),
        "evidence_id_1": text_lower.rfind("evidence_id_1"),
        "evidence_id_2": text_lower.rfind("evidence_id_2"),
    }
    best = max(positions, key=lambda k: positions[k])
    if positions[best] >= 0:
        label = best

    return label, confidence, text
