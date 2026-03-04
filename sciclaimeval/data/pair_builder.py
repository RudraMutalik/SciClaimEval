"""Reconstruct claim pairs from flat claim lists.

For Subtask 1, claims are paired via the ``claim_id_pair`` field:
claims sharing the same ``claim_id_pair`` value form a pair
(one Supported, one Refuted). Entries with ``claim_id_pair == "no pair"``
are unpaired (supported-only evidence).

For test inputs (no ``claim_id_pair`` field), we fall back to grouping
by identical claim text.
"""

from __future__ import annotations

import logging
from collections import defaultdict

from .types import Claim, ClaimPair

logger = logging.getLogger(__name__)


class PairBuilder:
    """Groups claims into pairs for joint reasoning and pair-consistent evaluation."""

    @staticmethod
    def build_pairs_task1(claims: list[Claim]) -> list[ClaimPair]:
        """Group Task 1 claims into pairs using ``claim_id_pair``.

        Falls back to claim-text matching when ``claim_id_pair`` is absent
        (e.g. test set inputs).
        """
        # Decide grouping strategy
        has_pair_field = any(
            c.claim_id_pair and c.claim_id_pair != "no pair" for c in claims
        )

        groups: dict[str, list[Claim]] = defaultdict(list)
        no_pair: list[Claim] = []

        if has_pair_field:
            for c in claims:
                if not c.claim_id_pair or c.claim_id_pair == "no pair":
                    no_pair.append(c)
                else:
                    groups[c.claim_id_pair].append(c)
        else:
            # Fallback: group by claim text (test set)
            for c in claims:
                groups[c.claim].append(c)

        pairs: list[ClaimPair] = []
        unpaired = 0

        for key, members in groups.items():
            pair = ClaimPair(claim_text=members[0].claim, claims=members)
            if len(members) == 2:
                for m in members:
                    if m.label == "Supported":
                        pair.supported = m
                    elif m.label == "Refuted":
                        pair.refuted = m
                # If labels are unavailable (test set), just assign both
                if pair.supported is None and pair.refuted is None:
                    pair.supported = members[0]
                    pair.refuted = members[1]
            elif len(members) == 1:
                pair.supported = members[0]
                unpaired += 1
            else:
                logger.warning(
                    "Unexpected group size %d for pair key '%s'",
                    len(members),
                    key,
                )
            pairs.append(pair)

        # Handle explicitly unpaired claims ("no pair")
        for c in no_pair:
            pair = ClaimPair(
                claim_text=c.claim, supported=c, claims=[c]
            )
            pairs.append(pair)
            unpaired += 1

        logger.info(
            "Built %d pairs (%d unpaired) from %d claims",
            len(pairs) - unpaired,
            unpaired,
            len(claims),
        )
        return pairs

    @staticmethod
    def build_pairs_task2(claims: list[Claim]) -> list[ClaimPair]:
        """For Subtask 2 each claim entry is already self-contained
        (two evidence IDs). We wrap each into a ClaimPair for uniformity."""
        pairs = []
        for c in claims:
            pairs.append(
                ClaimPair(claim_text=c.claim, claims=[c])
            )
        return pairs
