"""Extract plain text from rendered table PNGs with Tesseract OCR."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)


class TableOCR:
    """OCR table images and cache their transcripts as plain text files."""

    def __init__(self, cache_dir: str | Path, data_root: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.data_root = Path(data_root).resolve()
        self._memory_cache: dict[Path, str | None] = {}

    def extract(self, image_path: Path | None) -> str | None:
        """Return OCR text for *image_path*, or ``None`` if OCR is unavailable."""
        if image_path is None or not image_path.exists():
            return None

        resolved = image_path.resolve()
        if resolved in self._memory_cache:
            return self._memory_cache[resolved]

        cache_path = self._cache_path(resolved)
        if cache_path.exists():
            text = cache_path.read_text(encoding="utf-8").strip() or None
            self._memory_cache[resolved] = text
            return text

        try:
            text = self._run_ocr(resolved)
        except Exception:
            logger.warning("Table OCR failed for %s", resolved, exc_info=True)
            self._memory_cache[resolved] = None
            return None

        text = self._clean_text(text)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")
        result = text or None
        self._memory_cache[resolved] = result
        return result

    def _cache_path(self, image_path: Path) -> Path:
        try:
            relative = image_path.relative_to(self.data_root)
        except ValueError:
            relative = Path(image_path.name)
        return (self.cache_dir / relative).with_suffix(".txt")

    @staticmethod
    def _run_ocr(image_path: Path) -> str:
        import pytesseract

        with Image.open(image_path) as image:
            return pytesseract.image_to_string(
                image.convert("RGB"), lang="eng", config="--psm 6"
            )

    @staticmethod
    def _clean_text(text: str) -> str:
        lines = [" ".join(line.split()) for line in text.splitlines()]
        return "\n".join(line for line in lines if line).strip()
