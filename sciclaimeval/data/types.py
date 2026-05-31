"""Core data types for the SciClaimEval pipeline."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class Label(str, Enum):
    SUPPORTED = "Supported"
    REFUTED = "Refuted"


class EvidenceType(str, Enum):
    TABLE = "table"
    FIGURE = "figure"


class ContextUsage(str, Enum):
    NO = "no"
    YES = "yes"
    OTHER_SOURCES = "other sources"


class Claim(BaseModel):
    """A single claim entry from the dataset."""

    paper_id: str = ""
    claim_id: str = ""  # Task 1 identifier
    claim: str = ""
    label: str | None = None  # None for test set; "Supported"/"Refuted" or "evidence_id_1"/"evidence_id_2"
    caption: str = ""
    evi_type: EvidenceType = EvidenceType.TABLE
    evi_path: str = ""  # Task 1: path to evidence PNG
    evi_path_original: str | None = None  # Task 1 tables only: .tex/.html source
    context: str = ""
    domain: str = ""
    use_context: ContextUsage = ContextUsage.NO
    operation: str = ""  # How evidence was modified (Task 1 dev only)
    detail_others: str = ""  # Description when operation is "Others"
    paper_path: str = ""
    claim_id_pair: str = ""  # Task 1: pair group ID or "no pair"
    # Subtask-2 specific
    sample_id: str | None = None  # Task 2 identifier
    question: str | None = None  # Task 2 question text
    evidence_id_1: str | None = None  # Task 2: path to first evidence
    evidence_id_2: str | None = None  # Task 2: path to second evidence

    # Resolved absolute paths (filled by DataLoader)
    resolved_evi_path: Path | None = None
    resolved_evi_path_original: Path | None = None
    resolved_paper_path: Path | None = None
    resolved_evi_1_path: Path | None = None
    resolved_evi_2_path: Path | None = None

    model_config = {"use_enum_values": True}


class ClaimPair(BaseModel):
    """A pair of claims sharing the same claim text with opposing evidence."""

    claim_text: str
    supported: Claim | None = None
    refuted: Claim | None = None
    # For subtask 2: both claims have the same evidence but different IDs
    claims: list[Claim] = Field(default_factory=list)


class ProcessedEvidence(BaseModel):
    """Evidence after processing (parsing / diff detection)."""

    claim_id: str
    # Structured table content (markdown/JSON) if available
    structured_table: str | None = None
    # Base64-encoded PNG of the evidence
    image_b64: str | None = None
    # Base64-encoded diff overlay image (figures only)
    diff_image_b64: str | None = None
    # Diff summary text
    diff_summary: str | None = None
    # Retrieved paper context (for use_context == other_sources)
    retrieved_context: str | None = None


class VLMResponse(BaseModel):
    """A single response from a VLM."""

    model_config = {"protected_namespaces": ()}

    model_name: str
    predicted_label: str  # "Supported"/"Refuted" or "evidence_id_1"/"evidence_id_2"
    confidence: float | None = None
    reasoning: str = ""
    raw_response: str = ""
    # Populated by backends that expose token-level logprobs (OpenAI-family,
    # vLLM via OpenAI-compatible chat completions). Conventional keys when
    # present: "lp_supported", "lp_refuted", "p_supported". None means the
    # backend did not provide logprobs for this response.
    token_logprobs: dict[str, float] | None = None


class SampleResult(BaseModel):
    """All VLM responses for a single sample, pre-aggregation."""

    claim_id: str  # claim_id (task1) or sample_id (task2)
    responses: list[VLMResponse] = Field(default_factory=list)


class TaskPrediction(BaseModel):
    """Final prediction for a single sample after ensemble aggregation."""

    # Task 1: claim_id + pred_label; Task 2: sample_id + pred_label
    id_field: str  # "claim_id" or "sample_id"
    id_value: str
    pred_label: str
    score: float | None = None

    def to_submission_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {self.id_field: self.id_value, "pred_label": self.pred_label}
        if self.score is not None:
            d["score"] = round(self.score, 4)
        return d
