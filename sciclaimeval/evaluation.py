"""Evaluation metrics for SciClaimEval dev-set runs.

Mirrors the official evaluation script from:
https://github.com/SciClaimEval/sciclaimeval-shared-task/blob/main/evaluation/eval_script.py

Task 1 individual: Macro Precision / Recall / F1 (Supported vs Refuted)
Task 1 pair:       Pair Accuracy (both claims in a pair must be correct)
Task 2:            Accuracy
"""

from __future__ import annotations

import logging
from collections import defaultdict

from sklearn.metrics import precision_recall_fscore_support

from .data.types import Claim, ClaimPair, TaskPrediction

logger = logging.getLogger(__name__)


def evaluate_task1(
    predictions: list[TaskPrediction],
    claims: list[Claim],
    pairs: list[ClaimPair],
) -> dict[str, float | int]:
    """Compute Task 1 metrics against gold labels.

    Returns dict with:
      - precision, recall, macro_f1  (official individual metric)
      - pair_accuracy                (official pair metric)
      - correct_claims, total_claims
      - correct_pairs, total_pairs
    """
    # Build prediction lookup: claim_id -> pred_label
    pred_map: dict[str, str] = {}
    for p in predictions:
        pred_map[p.id_value] = p.pred_label

    # Build aligned prediction / gold lists (official order: iterate gold)
    pred_list: list[str] = []
    gold_list: list[str] = []
    for c in claims:
        if c.label and c.claim_id in pred_map:
            pred_list.append(pred_map[c.claim_id])
            gold_list.append(c.label)

    # --- Individual: Macro P / R / F1 (official metric) ---
    if gold_list:
        precision, recall, f1, _ = precision_recall_fscore_support(
            gold_list,
            pred_list,
            labels=["Supported", "Refuted"],
            average="macro",
            zero_division=0,
        )
    else:
        precision = recall = f1 = 0.0

    correct_claims = sum(
        1 for p, g in zip(pred_list, gold_list) if p == g
    )

    # --- Pair accuracy (official: group by claim_id_pair, case-insensitive) ---
    # Build gold lookup by claim_id for pair evaluation
    gold_by_id: dict[str, str] = {}
    pair_id_by_claim: dict[str, str] = {}
    for c in claims:
        if c.label:
            gold_by_id[c.claim_id] = c.label
        if c.claim_id_pair:
            pair_id_by_claim[c.claim_id] = c.claim_id_pair

    # Group claims by pair_id (matching official script)
    pair_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for c in claims:
        pair_id = c.claim_id_pair
        if not pair_id or pair_id == "no pair":
            continue
        pair_groups[pair_id].append({
            "id": c.claim_id,
            "label": c.label or "",
            "pred_label": pred_map.get(c.claim_id, ""),
        })

    correct_pairs = 0
    total_pairs = len(pair_groups)
    for items in pair_groups.values():
        all_correct = all(
            item["pred_label"].lower() == item["label"].lower()
            for item in items
        )
        if all_correct:
            correct_pairs += 1

    pair_acc = (correct_pairs / total_pairs) if total_pairs > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "macro_f1": round(f1, 4),
        "pair_accuracy": round(pair_acc, 4),
        "correct_claims": correct_claims,
        "total_claims": len(gold_list),
        "correct_pairs": correct_pairs,
        "total_pairs": total_pairs,
    }


def evaluate_task2(
    predictions: list[TaskPrediction],
    claims: list[Claim],
) -> dict[str, float | int]:
    """Compute Task 2 accuracy against gold labels.

    Returns dict with:
      - accuracy
      - correct, total
    """
    # Build prediction lookup: sample_id -> pred_label
    pred_map: dict[str, str] = {}
    for p in predictions:
        pred_map[p.id_value] = p.pred_label

    correct = 0
    total = 0
    for c in claims:
        if c.sample_id and c.label and c.sample_id in pred_map:
            total += 1
            if pred_map[c.sample_id] == c.label:
                correct += 1

    accuracy = (correct / total) if total > 0 else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": total,
    }
