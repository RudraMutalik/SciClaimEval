from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from sciclaimeval.data.types import Claim, ClaimPair
from sciclaimeval.prompts.strategies import PromptStrategy


class FakeOCR:
    def __init__(self) -> None:
        self.paths: list[Path] = []

    def extract(self, image_path: Path) -> str:
        self.paths.append(Path(image_path))
        return f"transcript-{Path(image_path).stem}"


def _make_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), "white").save(path)


def _claim(name: str, source_name: str) -> Claim:
    return Claim(
        claim_id=name,
        claim=f"Claim {name}",
        evi_type="table",
        evi_path=f"tables_png/test/{name}.png",
        evi_path_original=f"tables/test/{source_name}",
        resolved_evi_path=Path(f"tables_png/test/{name}.png"),
    )


class OCRPromptTests(unittest.TestCase):
    def test_joint_prompt_keeps_candidate_ocr_separate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            claim_a = _claim("a", "POISON_A.tex")
            claim_b = _claim("b", "POISON_B.html")
            claim_a.resolved_evi_path = root / "a.png"
            claim_b.resolved_evi_path = root / "b.png"
            _make_png(claim_a.resolved_evi_path)
            _make_png(claim_b.resolved_evi_path)
            fake_ocr = FakeOCR()

            pair = ClaimPair(
                claim_text=claim_a.claim,
                claims=[claim_a, claim_b],
            )
            strategy = PromptStrategy("joint_pair", table_ocr=fake_ocr)
            request = strategy.prepare_task1([pair])[0]

            self.assertIn("table text for Image A", request.text_prompt)
            self.assertIn("transcript-a", request.text_prompt)
            self.assertIn("table text for Image B", request.text_prompt)
            self.assertIn("transcript-b", request.text_prompt)
            self.assertNotIn("POISON_A", request.text_prompt)
            self.assertNotIn("POISON_B", request.text_prompt)
            self.assertEqual(
                fake_ocr.paths,
                [claim_a.resolved_evi_path, claim_b.resolved_evi_path],
            )

    def test_task2_dual_and_direct_prompts_include_both_ocr_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            claim_1 = _claim("one", "unused-one.tex")
            claim_2 = _claim("two", "unused-two.html")
            claim_1.resolved_evi_path = root / "one.png"
            claim_2.resolved_evi_path = root / "two.png"
            _make_png(claim_1.resolved_evi_path)
            _make_png(claim_2.resolved_evi_path)
            task2_claim = Claim(
                sample_id="pair",
                claim="Shared claim",
                evi_type="table",
                resolved_evi_1_path=claim_1.resolved_evi_path,
                resolved_evi_2_path=claim_2.resolved_evi_path,
            )

            strategy = PromptStrategy("independent", table_ocr=FakeOCR())
            dual_requests = strategy.prepare_task2(
                [task2_claim], task2_strategy="dual_verify"
            )
            direct_request = strategy.prepare_task2([task2_claim])[0]

            self.assertEqual(len(dual_requests), 2)
            for request in [*dual_requests, direct_request]:
                if request.task == 2 and request.sub_id:
                    expected_stem = "one" if request.sub_id == "evi1" else "two"
                    self.assertIn(f"transcript-{expected_stem}", request.text_prompt)
                else:
                    self.assertIn("table text for evidence_id_1", request.text_prompt)
                    self.assertIn("transcript-one", request.text_prompt)
                    self.assertIn("table text for evidence_id_2", request.text_prompt)
                    self.assertIn("transcript-two", request.text_prompt)

    def test_ocr_can_be_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            claim = _claim("plain", "unused.tex")
            claim.resolved_evi_path = root / "plain.png"
            _make_png(claim.resolved_evi_path)

            pair = ClaimPair(claim_text=claim.claim, claims=[claim])
            request = PromptStrategy(
                "independent", table_ocr=None
            ).prepare_task1([pair])[0]

            self.assertNotIn("OCR-extracted", request.text_prompt)
            self.assertNotIn("unused.tex", request.text_prompt)


if __name__ == "__main__":
    unittest.main()
