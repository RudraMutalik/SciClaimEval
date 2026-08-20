"""Prompt templates for SciClaimEval tasks."""

from __future__ import annotations

from typing import Any

# ======================================================================
# SYSTEM PROMPTS
# ======================================================================

SYSTEM_SCIENTIFIC_VERIFIER = (
    "You are an expert scientific claim verifier. Your task is to determine "
    "whether a textual claim from a scientific paper is supported or refuted "
    "by the provided evidence (a table or figure). You must reason carefully "
    "about the data presented in the evidence before making your judgment."
)

# ======================================================================
# TASK 1 — Independent single-sample prompts
# ======================================================================

TASK1_INDEPENDENT = """\
## Claim
{claim}

## Evidence
The evidence is provided as an image ({evi_type}). Examine it carefully.

{caption_block}
{context_block}
{ocr_text_block}

## Instructions
Determine whether the claim is **Supported** or **Refuted** by the evidence.
{cot_instruction}
After your reasoning, state your final answer on the last line in exactly this format:
**Answer: Supported** or **Answer: Refuted**
"""

# ======================================================================
# TASK 1 — Joint pair reasoning (both evidence images at once)
# ======================================================================

TASK1_JOINT_PAIR = """\
## Claim
{claim}

## Evidence
You are given TWO versions of the evidence ({evi_type}) for the same claim. \
One is the original evidence that **supports** the claim, and the other has been \
subtly modified so that it **refutes** the claim.

- **Image A** is the first evidence.
- **Image B** is the second evidence.

{caption_block}
{context_block}
{ocr_text_block}
{diff_block}

## Instructions
Compare the two evidence images carefully. Identify the specific differences \
between them and determine which evidence supports the claim and which refutes it.
{cot_instruction}
After your reasoning, state your final answer on the last line in exactly this format:
**Answer: Image A = Supported, Image B = Refuted**
or
**Answer: Image A = Refuted, Image B = Supported**
"""

# ======================================================================
# TASK 1 — Decomposition strategy
# ======================================================================

TASK1_DECOMPOSITION_PARSE = """\
## Evidence
The following image is a {evi_type} from a scientific paper.

{caption_block}

## Instructions
Describe the content of this evidence in exhaustive detail. \
For tables, list all column headers and cell values row by row. \
For figures, describe every data series, axis labels, legend entries, \
and notable data points.
"""

TASK1_DECOMPOSITION_VERIFY = """\
## Claim
{claim}

## Parsed Evidence Content
{parsed_evidence}

{context_block}

## Instructions
Based on the parsed evidence above, determine whether the claim is \
**Supported** or **Refuted**.
{cot_instruction}
State your final answer on the last line:
**Answer: Supported** or **Answer: Refuted**
"""

# ======================================================================
# TASK 2 — Evidence selection
# ======================================================================

TASK2_PROMPT = """\
## Claim
{claim}

## Evidence
You are given two pieces of evidence ({evi_type}). One is the original evidence \
that supports the claim, and the other has been subtly modified so that it no \
longer supports the claim. Your task is to identify which one is the original.

- **evidence_id_1** corresponds to the first image.
- **evidence_id_2** corresponds to the second image.

Either one could be the original — do not assume based on ordering.

{caption_block}
{context_block}
{ocr_text_block}
{diff_block}

## Instructions
Carefully compare both images side by side. The modification may be very subtle — \
for example, swapped rows or columns, changed numerical values, rearranged legends, \
or altered labels. Focus on the specific details mentioned in the claim and check \
which image's data actually matches.
{cot_instruction}
State your final answer on the last line in exactly this format:
**Answer: evidence_id_1** or **Answer: evidence_id_2**
"""

# ======================================================================
# Chain-of-thought instruction snippet
# ======================================================================

COT_INSTRUCTION = (
    "Think step by step. First describe what you observe in the evidence, "
    "then relate each observation to the claim, and finally reach your verdict."
)

NO_COT_INSTRUCTION = "Be concise. State your verdict directly."


# ======================================================================
# Builder
# ======================================================================


class PromptBuilder:
    """Fills prompt templates with claim/evidence data."""

    @staticmethod
    def build_task1_independent(
        claim: str,
        evi_type: str,
        caption: str = "",
        context: str = "",
        ocr_text: str | None = None,
        chain_of_thought: bool = True,
    ) -> str:
        return TASK1_INDEPENDENT.format(
            claim=claim,
            evi_type=evi_type,
            caption_block=f"**Caption:** {caption}" if caption else "",
            context_block=(
                f"**Context:** {context}" if context else ""
            ),
            ocr_text_block=(
                "**OCR-extracted table text (may contain recognition errors):**\n"
                f"{ocr_text}"
                if ocr_text
                else ""
            ),
            cot_instruction=COT_INSTRUCTION if chain_of_thought else NO_COT_INSTRUCTION,
        )

    @staticmethod
    def build_task1_joint_pair(
        claim: str,
        evi_type: str,
        caption: str = "",
        context: str = "",
        ocr_text_a: str | None = None,
        ocr_text_b: str | None = None,
        diff_description: str | None = None,
        chain_of_thought: bool = True,
    ) -> str:
        diff_block = ""
        if diff_description:
            diff_block = (
                f"**Difference summary:** {diff_description}\n"
                "A diff-highlighted overlay image is also provided."
            )
        return TASK1_JOINT_PAIR.format(
            claim=claim,
            evi_type=evi_type,
            caption_block=f"**Caption:** {caption}" if caption else "",
            context_block=(
                f"**Context:** {context}" if context else ""
            ),
            ocr_text_block=PromptBuilder._build_paired_ocr_block(
                "Image A", ocr_text_a, "Image B", ocr_text_b
            ),
            diff_block=diff_block,
            cot_instruction=COT_INSTRUCTION if chain_of_thought else NO_COT_INSTRUCTION,
        )

    @staticmethod
    def build_task1_decomposition_parse(
        evi_type: str,
        caption: str = "",
    ) -> str:
        return TASK1_DECOMPOSITION_PARSE.format(
            evi_type=evi_type,
            caption_block=f"**Caption:** {caption}" if caption else "",
        )

    @staticmethod
    def build_task1_decomposition_verify(
        claim: str,
        parsed_evidence: str,
        context: str = "",
        chain_of_thought: bool = True,
    ) -> str:
        return TASK1_DECOMPOSITION_VERIFY.format(
            claim=claim,
            parsed_evidence=parsed_evidence,
            context_block=(
                f"**Context:** {context}" if context else ""
            ),
            cot_instruction=COT_INSTRUCTION if chain_of_thought else NO_COT_INSTRUCTION,
        )

    @staticmethod
    def build_task2(
        claim: str,
        evi_type: str,
        caption: str = "",
        context: str = "",
        ocr_text_1: str | None = None,
        ocr_text_2: str | None = None,
        diff_description: str | None = None,
        chain_of_thought: bool = True,
    ) -> str:
        diff_block = ""
        if diff_description:
            diff_block = (
                f"**Difference summary:** {diff_description}\n"
                "A diff-highlighted overlay image is also provided."
            )
        return TASK2_PROMPT.format(
            claim=claim,
            evi_type=evi_type,
            caption_block=f"**Caption:** {caption}" if caption else "",
            context_block=(
                f"**Context:** {context}" if context else ""
            ),
            ocr_text_block=PromptBuilder._build_paired_ocr_block(
                "evidence_id_1", ocr_text_1, "evidence_id_2", ocr_text_2
            ),
            diff_block=diff_block,
            cot_instruction=COT_INSTRUCTION if chain_of_thought else NO_COT_INSTRUCTION,
        )

    @staticmethod
    def _build_paired_ocr_block(
        label_a: str,
        text_a: str | None,
        label_b: str,
        text_b: str | None,
    ) -> str:
        blocks: list[str] = []
        if text_a:
            blocks.append(
                f"**OCR-extracted table text for {label_a} "
                f"(may contain recognition errors):**\n{text_a}"
            )
        if text_b:
            blocks.append(
                f"**OCR-extracted table text for {label_b} "
                f"(may contain recognition errors):**\n{text_b}"
            )
        return "\n\n".join(blocks)
