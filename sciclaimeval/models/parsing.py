"""Shared VLM response parsing logic."""

from __future__ import annotations

import re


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
