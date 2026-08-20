from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from sciclaimeval.evidence.table_ocr import TableOCR


def _make_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), "white").save(path)


class TableOCRTests(unittest.TestCase):
    def test_extract_cleans_and_caches_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "data" / "tables_png" / "test" / "table.png"
            cache_dir = root / "cache" / "ocr"
            _make_png(image_path)

            ocr = TableOCR(cache_dir=cache_dir, data_root=root / "data")
            with patch.object(
                TableOCR,
                "_run_ocr",
                return_value="  Column   A  \n\n Value    42  ",
            ) as run_ocr:
                self.assertEqual(ocr.extract(image_path), "Column A\nValue 42")
                self.assertEqual(ocr.extract(image_path), "Column A\nValue 42")
                run_ocr.assert_called_once_with(image_path)

            cache_path = (
                cache_dir / "tables_png" / "test" / "table.txt"
            )
            self.assertEqual(cache_path.read_text(encoding="utf-8"), "Column A\nValue 42")

            fresh_ocr = TableOCR(cache_dir=cache_dir, data_root=root / "data")
            with patch.object(
                TableOCR,
                "_run_ocr",
                side_effect=AssertionError("disk cache was not used"),
            ):
                self.assertEqual(fresh_ocr.extract(image_path), "Column A\nValue 42")

    def test_extract_falls_back_to_none_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "data" / "tables_png" / "test" / "table.png"
            _make_png(image_path)
            ocr = TableOCR(cache_dir=root / "cache", data_root=root / "data")

            with self.assertLogs("sciclaimeval.evidence.table_ocr", level="WARNING"):
                with patch.object(
                    TableOCR,
                    "_run_ocr",
                    side_effect=RuntimeError("OCR unavailable"),
                ) as run_ocr:
                    self.assertIsNone(ocr.extract(image_path))
                    self.assertIsNone(ocr.extract(image_path))
                    run_ocr.assert_called_once_with(image_path)


if __name__ == "__main__":
    unittest.main()
