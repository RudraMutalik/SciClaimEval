"""High-level prompting strategies that orchestrate template filling +
image assembly for different reasoning approaches."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ..data.types import Claim, ClaimPair, EvidenceType
from ..evidence.context import ContextRouter
from ..evidence.figure_diff import FigureDiff
from ..evidence.table_ocr import TableOCR
from ..models.base import VLMBackend
from .templates import PromptBuilder

logger = logging.getLogger(__name__)


@dataclass
class PromptPayload:
    """Everything needed to call a VLM for one logical inference unit."""

    text_prompt: str
    images_b64: list[str] = field(default_factory=list)
    # Metadata for result mapping
    claim_ids: list[str] = field(default_factory=list)
    task: int = 1
    sub_id: str = ""  # "evi1" or "evi2" for dual_verify Task 2 strategy


class PromptStrategy:
    """Builds PromptPayloads for claims / claim-pairs using the configured
    strategy (independent, joint_pair, or decomposition)."""

    def __init__(
        self,
        strategy: Literal["independent", "joint_pair", "decomposition"],
        *,
        chain_of_thought: bool = True,
        table_ocr: TableOCR | None = None,
        figure_diff: FigureDiff | None = None,
        context_router: ContextRouter | None = None,
    ) -> None:
        self.strategy = strategy
        self.cot = chain_of_thought
        self.table_ocr = table_ocr
        self.figure_diff = figure_diff or FigureDiff()
        self.context_router = context_router or ContextRouter()

    # ------------------------------------------------------------------
    # Task 1
    # ------------------------------------------------------------------

    def prepare_task1(
        self, pairs: list[ClaimPair]
    ) -> list[PromptPayload]:
        """Build payloads for all Task 1 pairs."""
        if self.strategy == "joint_pair":
            return self._prepare_task1_joint(pairs)
        elif self.strategy == "decomposition":
            return self._prepare_task1_decomposition(pairs)
        else:
            return self._prepare_task1_independent(pairs)

    def _prepare_task1_independent(
        self, pairs: list[ClaimPair]
    ) -> list[PromptPayload]:
        payloads: list[PromptPayload] = []
        for pair in pairs:
            for claim in pair.claims:
                payload = self._build_independent_payload(claim)
                if payload:
                    payloads.append(payload)
        return payloads

    def _prepare_task1_joint(
        self, pairs: list[ClaimPair]
    ) -> list[PromptPayload]:
        payloads: list[PromptPayload] = []
        for pair in pairs:
            if len(pair.claims) == 2:
                payload = self._build_joint_payload(pair)
                if payload:
                    payloads.append(payload)
            else:
                # Unpaired sample → fall back to independent
                for claim in pair.claims:
                    p = self._build_independent_payload(claim)
                    if p:
                        payloads.append(p)
        return payloads

    def _prepare_task1_decomposition(
        self, pairs: list[ClaimPair]
    ) -> list[PromptPayload]:
        """Decomposition produces two-step payloads. The first step is an
        evidence parsing prompt (no claim), and the second is a verification
        prompt using the parsed output. For simplicity we emit them as
        separate payloads marked with a ``decomposition_step`` attribute."""
        payloads: list[PromptPayload] = []
        for pair in pairs:
            for claim in pair.claims:
                parse_payload, verify_payload = self._build_decomposition_payloads(claim)
                if parse_payload and verify_payload:
                    payloads.append(parse_payload)
                    payloads.append(verify_payload)
        return payloads

    # ------------------------------------------------------------------
    # Task 2
    # ------------------------------------------------------------------

    def prepare_task2(
        self, claims: list[Claim], *, task2_strategy: str = "direct",
    ) -> list[PromptPayload]:
        if task2_strategy == "dual_verify":
            return self._prepare_task2_dual_verify(claims)
        payloads: list[PromptPayload] = []
        for claim in claims:
            payload = self._build_task2_payload(claim)
            if payload:
                payloads.append(payload)
        return payloads

    def _prepare_task2_dual_verify(
        self, claims: list[Claim],
    ) -> list[PromptPayload]:
        """Generate two Task-1-style verification payloads per Task 2 sample.

        Each evidence image is evaluated independently with the claim using the
        Task 1 independent template.  The evidence that gets a stronger
        "Supported" signal is predicted as the original.
        """
        payloads: list[PromptPayload] = []
        for claim in claims:
            sample_id = claim.sample_id or claim.claim_id
            for evi_key, evi_path in [
                ("evi1", claim.resolved_evi_1_path),
                ("evi2", claim.resolved_evi_2_path),
            ]:
                img_b64 = self._load_image(evi_path)
                if img_b64 is None:
                    logger.warning("Cannot load %s for %s", evi_key, sample_id)
                    continue

                context = self.context_router.get_context(claim)
                ocr_text = self._get_table_ocr(claim.evi_type, evi_path)

                prompt = PromptBuilder.build_task1_independent(
                    claim=claim.claim,
                    evi_type=claim.evi_type,
                    caption=claim.caption,
                    context=context,
                    ocr_text=ocr_text,
                    chain_of_thought=self.cot,
                )
                payloads.append(PromptPayload(
                    text_prompt=prompt,
                    images_b64=[img_b64],
                    claim_ids=[sample_id],
                    task=2,
                    sub_id=evi_key,
                ))
        return payloads

    # ------------------------------------------------------------------
    # Payload builders
    # ------------------------------------------------------------------

    def _build_independent_payload(self, claim: Claim) -> PromptPayload | None:
        img_b64 = self._load_image(claim.resolved_evi_path)
        if img_b64 is None:
            logger.warning("Cannot load evidence for %s", claim.claim_id)
            return None

        context = self.context_router.get_context(claim)
        ocr_text = self._get_table_ocr(claim.evi_type, claim.resolved_evi_path)

        prompt = PromptBuilder.build_task1_independent(
            claim=claim.claim,
            evi_type=claim.evi_type,
            caption=claim.caption,
            context=context,
            ocr_text=ocr_text,
            chain_of_thought=self.cot,
        )
        return PromptPayload(
            text_prompt=prompt,
            images_b64=[img_b64],
            claim_ids=[claim.claim_id],
            task=1,
        )

    def _build_joint_payload(self, pair: ClaimPair) -> PromptPayload | None:
        claim_a = pair.claims[0]
        claim_b = pair.claims[1]

        img_a = self._load_image(claim_a.resolved_evi_path)
        img_b = self._load_image(claim_b.resolved_evi_path)
        if img_a is None or img_b is None:
            logger.warning("Cannot load both images for pair: %s", pair.claim_text[:60])
            return None

        images = [img_a, img_b]

        # Optionally compute diff overlay for figures
        diff_desc = None
        if claim_a.evi_type == EvidenceType.FIGURE and self.figure_diff:
            if claim_a.resolved_evi_path and claim_b.resolved_evi_path:
                diff_result = self.figure_diff.compute_diff(
                    claim_a.resolved_evi_path, claim_b.resolved_evi_path
                )
                if diff_result and diff_result.diff_image_b64:
                    images.append(diff_result.diff_image_b64)
                    diff_desc = diff_result.description

        context = self.context_router.get_context(claim_a)
        ocr_text_a = self._get_table_ocr(
            claim_a.evi_type, claim_a.resolved_evi_path
        )
        ocr_text_b = self._get_table_ocr(
            claim_b.evi_type, claim_b.resolved_evi_path
        )

        prompt = PromptBuilder.build_task1_joint_pair(
            claim=claim_a.claim,
            evi_type=claim_a.evi_type,
            caption=claim_a.caption,
            context=context,
            ocr_text_a=ocr_text_a,
            ocr_text_b=ocr_text_b,
            diff_description=diff_desc,
            chain_of_thought=self.cot,
        )
        return PromptPayload(
            text_prompt=prompt,
            images_b64=images,
            claim_ids=[claim_a.claim_id, claim_b.claim_id],
            task=1,
        )

    def _build_decomposition_payloads(
        self, claim: Claim
    ) -> tuple[PromptPayload | None, PromptPayload | None]:
        img_b64 = self._load_image(claim.resolved_evi_path)
        if img_b64 is None:
            return None, None

        parse_prompt = PromptBuilder.build_task1_decomposition_parse(
            evi_type=claim.evi_type,
            caption=claim.caption,
        )
        parse_payload = PromptPayload(
            text_prompt=parse_prompt,
            images_b64=[img_b64],
            claim_ids=[claim.claim_id],
            task=1,
        )
        # The verify payload has a placeholder for parsed evidence —
        # the pipeline must fill it after running the parse step.
        context = self.context_router.get_context(claim)
        verify_prompt = PromptBuilder.build_task1_decomposition_verify(
            claim=claim.claim,
            parsed_evidence="{PARSED_EVIDENCE_PLACEHOLDER}",
            context=context,
            chain_of_thought=self.cot,
        )
        verify_payload = PromptPayload(
            text_prompt=verify_prompt,
            images_b64=[],
            claim_ids=[claim.claim_id],
            task=1,
        )
        return parse_payload, verify_payload

    def _build_task2_payload(self, claim: Claim) -> PromptPayload | None:
        img1 = self._load_image(claim.resolved_evi_1_path)
        img2 = self._load_image(claim.resolved_evi_2_path)
        if img1 is None or img2 is None:
            logger.warning("Cannot load evidence pair for %s", claim.sample_id)
            return None

        images = [img1, img2]

        diff_desc = None
        if self.figure_diff and claim.resolved_evi_1_path and claim.resolved_evi_2_path:
            diff_result = self.figure_diff.compute_diff(
                claim.resolved_evi_1_path, claim.resolved_evi_2_path
            )
            if diff_result and diff_result.diff_image_b64:
                images.append(diff_result.diff_image_b64)
                diff_desc = diff_result.description

        context = self.context_router.get_context(claim)
        ocr_text_1 = self._get_table_ocr(claim.evi_type, claim.resolved_evi_1_path)
        ocr_text_2 = self._get_table_ocr(claim.evi_type, claim.resolved_evi_2_path)

        prompt = PromptBuilder.build_task2(
            claim=claim.claim,
            evi_type=claim.evi_type,
            caption=claim.caption,
            context=context,
            ocr_text_1=ocr_text_1,
            ocr_text_2=ocr_text_2,
            diff_description=diff_desc,
            chain_of_thought=self.cot,
        )
        return PromptPayload(
            text_prompt=prompt,
            images_b64=images,
            claim_ids=[claim.sample_id or claim.claim_id],
            task=2,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_image(path: Path | None) -> str | None:
        if path is None or not path.exists():
            return None
        return VLMBackend.load_and_fit_image_b64(path)

    def _get_table_ocr(
        self, evi_type: EvidenceType | str, image_path: Path | None
    ) -> str | None:
        if evi_type != EvidenceType.TABLE or self.table_ocr is None:
            return None
        return self.table_ocr.extract(image_path)
