"""Compute visual differences between paired figure evidence images."""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw

logger = logging.getLogger(__name__)


class FigureDiff:
    """Detects and highlights pixel-level differences between two figure images.

    This is used for joint pair reasoning — given the original and modified
    evidence for the same claim, the diff overlay helps the VLM focus on
    exactly the regions that were manipulated.
    """

    def __init__(self, ssim_threshold: float = 0.98) -> None:
        self.ssim_threshold = ssim_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_diff(
        self,
        img_path_a: Path,
        img_path_b: Path,
    ) -> DiffResult | None:
        """Compare two images and return a DiffResult, or None if
        the images are too similar or cannot be loaded."""
        try:
            img_a = Image.open(img_path_a).convert("RGB")
            img_b = Image.open(img_path_b).convert("RGB")
        except Exception:
            logger.warning(
                "Cannot load image pair: %s, %s", img_path_a, img_path_b,
                exc_info=True,
            )
            return None

        # Resize to common dimensions if needed
        if img_a.size != img_b.size:
            target = (
                max(img_a.width, img_b.width),
                max(img_a.height, img_b.height),
            )
            img_a = img_a.resize(target, Image.LANCZOS)
            img_b = img_b.resize(target, Image.LANCZOS)

        ssim = self._compute_ssim(img_a, img_b)
        if ssim > self.ssim_threshold:
            logger.debug(
                "Images nearly identical (SSIM=%.4f), skipping diff", ssim
            )
            return DiffResult(ssim=ssim, diff_image_b64=None, description="Images are nearly identical.")

        diff_img = self._create_diff_overlay(img_a, img_b)
        diff_b64 = self._image_to_b64(diff_img)
        description = self._describe_diff_regions(img_a, img_b)

        return DiffResult(
            ssim=ssim,
            diff_image_b64=diff_b64,
            description=description,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_ssim(img_a: Image.Image, img_b: Image.Image) -> float:
        """Simplified SSIM using numpy (avoids heavy scikit-image import
        when not strictly needed)."""
        a = np.array(img_a, dtype=np.float64)
        b = np.array(img_b, dtype=np.float64)

        mu_a = a.mean()
        mu_b = b.mean()
        sigma_a_sq = a.var()
        sigma_b_sq = b.var()
        sigma_ab = ((a - mu_a) * (b - mu_b)).mean()

        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2

        ssim = ((2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)) / (
            (mu_a**2 + mu_b**2 + c1) * (sigma_a_sq + sigma_b_sq + c2)
        )
        return float(ssim)

    @staticmethod
    def _create_diff_overlay(
        img_a: Image.Image, img_b: Image.Image
    ) -> Image.Image:
        """Create a side-by-side image with diff regions highlighted in red."""
        diff = ImageChops.difference(img_a, img_b)
        # Convert diff to grayscale and threshold
        diff_gray = diff.convert("L")
        threshold = 30
        diff_array = np.array(diff_gray)
        mask = (diff_array > threshold).astype(np.uint8) * 255
        mask_img = Image.fromarray(mask, mode="L")

        # Create overlay on img_a with red highlights
        overlay = img_a.copy()
        red_layer = Image.new("RGB", img_a.size, (255, 0, 0))
        overlay = Image.composite(red_layer, overlay, mask_img)

        # Side by side: img_a | overlay | img_b
        width = img_a.width
        height = img_a.height
        canvas = Image.new("RGB", (width * 3 + 20, height + 40), (255, 255, 255))
        canvas.paste(img_a, (0, 30))
        canvas.paste(overlay, (width + 10, 30))
        canvas.paste(img_b, (width * 2 + 20, 30))

        # Add labels
        draw = ImageDraw.Draw(canvas)
        draw.text((width // 2 - 30, 5), "Image A", fill=(0, 0, 0))
        draw.text((width + 10 + width // 2 - 20, 5), "Diff", fill=(255, 0, 0))
        draw.text((width * 2 + 20 + width // 2 - 30, 5), "Image B", fill=(0, 0, 0))

        return canvas

    @staticmethod
    def _describe_diff_regions(
        img_a: Image.Image, img_b: Image.Image
    ) -> str:
        """Generate a textual summary of where differences occur."""
        diff = ImageChops.difference(img_a, img_b)
        diff_array = np.array(diff.convert("L"))
        threshold = 30
        mask = diff_array > threshold

        if not mask.any():
            return "No significant differences detected."

        total_pixels = mask.size
        changed_pixels = int(mask.sum())
        pct = changed_pixels / total_pixels * 100

        # Find bounding box of changes
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        h, w = mask.shape
        # Describe region in terms of quadrants
        cy, cx = h / 2, w / 2
        region_center_y = (rmin + rmax) / 2
        region_center_x = (cmin + cmax) / 2

        vert = "top" if region_center_y < cy else "bottom"
        horiz = "left" if region_center_x < cx else "right"

        return (
            f"Approximately {pct:.1f}% of pixels differ. "
            f"Changes concentrated in the {vert}-{horiz} region "
            f"(rows {rmin}-{rmax}, cols {cmin}-{cmax} of {h}x{w})."
        )

    @staticmethod
    def _image_to_b64(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")


class DiffResult:
    """Container for figure diff results."""

    __slots__ = ("ssim", "diff_image_b64", "description")

    def __init__(
        self,
        ssim: float,
        diff_image_b64: str | None,
        description: str,
    ) -> None:
        self.ssim = ssim
        self.diff_image_b64 = diff_image_b64
        self.description = description
