"""Ensemble aggregation with pair-consistency enforcement."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict
from typing import Literal

from ..data.types import ClaimPair, SampleResult, TaskPrediction, VLMResponse

logger = logging.getLogger(__name__)


_LOGIT_CLAMP = 1e-6


def _logit(p: float) -> float:
    """Log-odds of *p*, clamped to avoid ±inf."""
    p = min(max(p, _LOGIT_CLAMP), 1.0 - _LOGIT_CLAMP)
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class EnsembleAggregator:
    """Aggregates VLM responses across models and self-consistency samples.

    Supports:
    - majority_vote: simple majority across all responses
    - weighted_vote: weight by model (configurable)
    - confidence_weighted: weight by each response's confidence score

    Optionally enforces pair consistency for Task 1: exactly one Supported
    and one Refuted per claim pair.
    """

    def __init__(
        self,
        method: Literal[
            "majority_vote", "weighted_vote", "confidence_weighted"
        ] = "weighted_vote",
        pair_consistency: bool = True,
        model_weights: dict[str, float] | None = None,
    ) -> None:
        self.method = method
        self.pair_consistency = pair_consistency
        self.model_weights = model_weights or {}

    # ------------------------------------------------------------------
    # Task 1 aggregation
    # ------------------------------------------------------------------

    def aggregate_task1(
        self,
        results: dict[str, SampleResult],
        pairs: list[ClaimPair],
    ) -> list[TaskPrediction]:
        """Aggregate results for Task 1.

        Parameters
        ----------
        results : dict[str, SampleResult]
            Mapping from claim_id to all VLM responses for that claim.
        pairs : list[ClaimPair]
            Claim pairs for pair-consistency enforcement.
        """
        # First, compute raw aggregated scores per claim_id
        raw_predictions: dict[str, tuple[str, float]] = {}
        for claim_id, sample_result in results.items():
            label, score = self._aggregate_responses(
                sample_result.responses, valid_labels={"Supported", "Refuted"}
            )
            raw_predictions[claim_id] = (label, score)

        # Apply pair consistency if enabled
        if self.pair_consistency:
            raw_predictions = self._enforce_pair_consistency(
                raw_predictions, pairs
            )

        # Build final predictions
        predictions: list[TaskPrediction] = []
        for claim_id, (label, score) in raw_predictions.items():
            predictions.append(
                TaskPrediction(
                    id_field="claim_id",
                    id_value=claim_id,
                    pred_label=label,
                    score=score,
                )
            )
        return predictions

    # ------------------------------------------------------------------
    # Task 1 — Joint pair result splitting
    # ------------------------------------------------------------------

    def split_joint_pair_results(
        self,
        joint_results: dict[tuple[str, str], SampleResult],
    ) -> dict[str, SampleResult]:
        """Convert joint-pair VLM responses (which contain labels for Image A
        and Image B) into per-claim SampleResults.

        Parameters
        ----------
        joint_results : dict[(claim_id_a, claim_id_b), SampleResult]
            Each SampleResult contains responses whose predicted_label
            indicates assignments for both images (e.g.
            "Image A = Supported, Image B = Refuted").
        """
        per_claim: dict[str, SampleResult] = {}

        for (cid_a, cid_b), sample_result in joint_results.items():
            if cid_a not in per_claim:
                per_claim[cid_a] = SampleResult(claim_id=cid_a)
            if cid_b not in per_claim:
                per_claim[cid_b] = SampleResult(claim_id=cid_b)

            for resp in sample_result.responses:
                label_a, label_b = self._parse_joint_label(resp.predicted_label)
                per_claim[cid_a].responses.append(
                    VLMResponse(
                        model_name=resp.model_name,
                        predicted_label=label_a,
                        confidence=resp.confidence,
                        reasoning=resp.reasoning,
                        raw_response=resp.raw_response,
                    )
                )
                per_claim[cid_b].responses.append(
                    VLMResponse(
                        model_name=resp.model_name,
                        predicted_label=label_b,
                        confidence=resp.confidence,
                        reasoning=resp.reasoning,
                        raw_response=resp.raw_response,
                    )
                )

        return per_claim

    @staticmethod
    def _parse_joint_label(raw_label: str) -> tuple[str, str]:
        """Parse 'Image A = Supported, Image B = Refuted' style labels."""
        raw = raw_label.strip().lower()

        # Pattern: image a = X, image b = Y
        m = re.search(
            r"image\s*a\s*[=:]\s*(supported|refuted).*image\s*b\s*[=:]\s*(supported|refuted)",
            raw,
        )
        if m:
            return m.group(1).capitalize(), m.group(2).capitalize()

        # Fallback: look for last occurrence pattern
        if "image a" in raw and "supported" in raw:
            a_idx = raw.index("image a")
            s_idx = raw.find("supported")
            r_idx = raw.find("refuted")
            # Determine which label is closer to "image a"
            if s_idx != -1 and (r_idx == -1 or abs(s_idx - a_idx) < abs(r_idx - a_idx)):
                return "Supported", "Refuted"
            else:
                return "Refuted", "Supported"

        # Default: cannot parse
        return "Supported", "Refuted"

    # ------------------------------------------------------------------
    # Task 2 aggregation
    # ------------------------------------------------------------------

    def aggregate_task2(
        self,
        results: dict[str, SampleResult],
    ) -> list[TaskPrediction]:
        predictions: list[TaskPrediction] = []
        for sample_id, sample_result in results.items():
            label, score = self._aggregate_responses(
                sample_result.responses,
                valid_labels={"evidence_id_1", "evidence_id_2"},
            )
            predictions.append(
                TaskPrediction(
                    id_field="sample_id",
                    id_value=sample_id,
                    pred_label=label,
                    score=score,
                )
            )
        return predictions

    # ------------------------------------------------------------------
    # Task 2 — Dual verify aggregation
    # ------------------------------------------------------------------

    def aggregate_task2_from_dual_verify(
        self,
        evi1_results: dict[str, SampleResult],
        evi2_results: dict[str, SampleResult],
        *,
        tie_threshold: float = 1.0,
    ) -> tuple[list[TaskPrediction], list[str]]:
        """Aggregate Task 2 dual_verify with joint log-odds.

        For each sample and each backend, compute ``p_supported`` from token
        logprobs when available (mean of per-response ``p_supported``) and from
        Laplace-smoothed vote share otherwise.  The per-backend logit
        difference ``logit(p1) - logit(p2)`` is averaged across backends.
        ``|logit_diff| < tie_threshold`` flags the sample ambiguous; the
        caller can route those to the comparative ``direct`` Task 2 prompt.

        Returns ``(predictions, ambiguous_sample_ids)``.
        """
        predictions: list[TaskPrediction] = []
        ambiguous: list[str] = []
        all_sample_ids = set(evi1_results) | set(evi2_results)

        for sample_id in sorted(all_sample_ids):
            r1 = evi1_results.get(sample_id, SampleResult(claim_id=sample_id)).responses
            r2 = evi2_results.get(sample_id, SampleResult(claim_id=sample_id)).responses
            p1_by_backend = self._p_supported_per_backend(r1)
            p2_by_backend = self._p_supported_per_backend(r2)

            shared = p1_by_backend.keys() & p2_by_backend.keys()
            if shared:
                diffs = [
                    _logit(p1_by_backend[b]) - _logit(p2_by_backend[b])
                    for b in shared
                ]
                logit_diff = sum(diffs) / len(diffs)
            else:
                logit_diff = 0.0

            if abs(logit_diff) < tie_threshold:
                ambiguous.append(sample_id)

            pred_label = "evidence_id_1" if logit_diff >= 0 else "evidence_id_2"
            confidence = _sigmoid(abs(logit_diff))

            predictions.append(TaskPrediction(
                id_field="sample_id",
                id_value=sample_id,
                pred_label=pred_label,
                score=confidence,
            ))
        return predictions, ambiguous

    def _p_supported_per_backend(
        self, responses: list[VLMResponse],
    ) -> dict[str, float]:
        """Per-model ``p_supported`` from a list of VLMResponses.

        For each model, if any response carries ``token_logprobs.p_supported``,
        average them.  Otherwise fall back to the Laplace-smoothed vote share
        ``(n_supported + 0.5) / (n_total + 1)`` over parsed labels.
        """
        if not responses:
            return {}
        by_model: dict[str, list[VLMResponse]] = defaultdict(list)
        for resp in responses:
            by_model[resp.model_name].append(resp)

        out: dict[str, float] = {}
        for model_name, rs in by_model.items():
            lp_probs: list[float] = []
            for r in rs:
                if r.token_logprobs and "p_supported" in r.token_logprobs:
                    lp_probs.append(float(r.token_logprobs["p_supported"]))
            if lp_probs:
                out[model_name] = sum(lp_probs) / len(lp_probs)
                continue
            # Laplace-smoothed vote share fallback.
            n_sup = 0
            n_total = 0
            for r in rs:
                label = self._normalise_label(
                    r.predicted_label, {"Supported", "Refuted"},
                )
                n_total += 1
                if label == "Supported":
                    n_sup += 1
            out[model_name] = (n_sup + 0.5) / (n_total + 1) if n_total else 0.5
        return out

    def _supported_score(self, responses: list[VLMResponse]) -> float:
        """Compute the weighted 'Supported' proportion from Task-1 responses.

        Retained for backwards compatibility; the dual_verify path now uses
        ``_p_supported_per_backend`` which is aware of token logprobs and
        groups responses by model.
        """
        if not responses:
            return 0.0
        supported_weight = 0.0
        total_weight = 0.0
        for resp in responses:
            label = self._normalise_label(resp.predicted_label, {"Supported", "Refuted"})
            weight = self._get_weight(resp)
            total_weight += weight
            if label == "Supported":
                supported_weight += weight
        return supported_weight / total_weight if total_weight > 0 else 0.0

    # ------------------------------------------------------------------
    # Core aggregation logic
    # ------------------------------------------------------------------

    def _aggregate_responses(
        self,
        responses: list[VLMResponse],
        valid_labels: set[str],
    ) -> tuple[str, float]:
        """Return (winning_label, confidence_score)."""
        if not responses:
            # Fallback
            default = sorted(valid_labels)[0]
            return default, 0.0

        scores: Counter[str] = Counter()

        for resp in responses:
            label = self._normalise_label(resp.predicted_label, valid_labels)
            weight = self._get_weight(resp)
            scores[label] += weight

        total = sum(scores.values()) or 1.0
        winner = scores.most_common(1)[0][0]
        confidence = scores[winner] / total

        return winner, confidence

    def _get_weight(self, resp: VLMResponse) -> float:
        if self.method == "majority_vote":
            return 1.0
        elif self.method == "weighted_vote":
            return self.model_weights.get(resp.model_name, 1.0)
        elif self.method == "confidence_weighted":
            return resp.confidence if resp.confidence is not None else 0.5
        return 1.0

    @staticmethod
    def _normalise_label(label: str, valid_labels: set[str]) -> str:
        """Map a raw label string to one of the valid labels."""
        label_lower = label.strip().lower()
        for vl in valid_labels:
            if vl.lower() in label_lower:
                return vl
        # Fallback to first valid label alphabetically
        return sorted(valid_labels)[0]

    # ------------------------------------------------------------------
    # Pair consistency enforcement
    # ------------------------------------------------------------------

    def _enforce_pair_consistency(
        self,
        predictions: dict[str, tuple[str, float]],
        pairs: list[ClaimPair],
    ) -> dict[str, tuple[str, float]]:
        """For each pair, ensure exactly one Supported and one Refuted.

        If both are predicted the same, flip the one with lower confidence.
        """
        for pair in pairs:
            if len(pair.claims) != 2:
                continue
            cid_a = pair.claims[0].claim_id
            cid_b = pair.claims[1].claim_id
            if cid_a not in predictions or cid_b not in predictions:
                continue

            label_a, conf_a = predictions[cid_a]
            label_b, conf_b = predictions[cid_b]

            if label_a != label_b:
                # Already consistent
                continue

            # Both same label → flip the less confident one
            if conf_a <= conf_b:
                flipped = "Refuted" if label_a == "Supported" else "Supported"
                predictions[cid_a] = (flipped, conf_a)
                logger.debug(
                    "Pair consistency: flipped %s from %s to %s",
                    cid_a, label_a, flipped,
                )
            else:
                flipped = "Refuted" if label_b == "Supported" else "Supported"
                predictions[cid_b] = (flipped, conf_b)
                logger.debug(
                    "Pair consistency: flipped %s from %s to %s",
                    cid_b, label_b, flipped,
                )

        return predictions
