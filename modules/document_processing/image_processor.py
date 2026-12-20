"""Image loading and OpenCV/Pillow preprocessing utilities prior to OCR."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


class ImageProcessingError(Exception):
    """Raised when an image file is corrupted, empty, or unreadable."""


@dataclass(frozen=True)
class PreprocessedImage:
    """Processed image array and quality diagnostics ready for OCR."""

    page_number: int
    original_size: tuple[int, int]
    processed_size: tuple[int, int]
    image_array: np.ndarray
    quality_metrics: dict[str, Any]
    warnings: list[str]


def load_image(image_path: Path) -> Image.Image:
    """Load an image with Pillow, apply EXIF orientation, and convert to RGB."""
    if not image_path.is_file():
        raise ImageProcessingError(f"Image file not found: {image_path.name}")

    try:
        with Image.open(image_path) as img:
            transposed = ImageOps.exif_transpose(img)
            rgb = transposed.convert("RGB")
            rgb.load()
            return rgb
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageProcessingError(
            f"Unable to read image '{image_path.name}': {exc}"
        ) from exc


def _downscale_if_oversized(
    gray: np.ndarray,
    max_dim: int = 2000,
) -> tuple[np.ndarray, bool]:
    """Shrink oversized phone-camera or high-DPI images before OpenCV & EasyOCR passes."""
    height, width = gray.shape[:2]
    longest = max(width, height)
    if longest <= max_dim:
        return gray, False

    scale = max_dim / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, True


def _upscale_if_small(
    gray: np.ndarray,
    min_width: int = 900,
    min_height: int = 550,
    max_dim: int = 2000,
) -> tuple[np.ndarray, bool]:
    """Modestly upscale compact images (<900x550) up to 1.8x without bloating pixel count."""
    height, width = gray.shape[:2]
    if width >= min_width and height >= min_height:
        return gray, False

    scale_w = min_width / max(width, 1)
    scale_h = min_height / max(height, 1)
    scale = min(max(1.5, scale_w, scale_h), 1.8)

    new_w = min(int(round(width * scale)), max_dim)
    new_h = min(int(round(height * scale)), max_dim)
    if new_w <= width and new_h <= height:
        return gray, False

    resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return resized, True


def preprocess_image_for_ocr(
    image: Image.Image,
    page_number: int = 1,
    apply_threshold: bool | str = "auto",
) -> PreprocessedImage:
    """Convert to grayscale, bound extreme dimensions, enhance contrast, and threshold when useful."""
    if image is None or image.width == 0 or image.height == 0:
        raise ImageProcessingError("Image has zero width or height.")

    original_size = (image.width, image.height)
    rgb_array = np.array(image.convert("RGB"))
    gray_raw = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    gray, was_downscaled = _downscale_if_oversized(gray_raw)

    # Measure quality on bounded grayscale image using percentile dynamic range so
    # crisp sparse text on clean white pages is not misclassified as low contrast.
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    dynamic_range = float(np.percentile(gray, 99) - np.percentile(gray, 1))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    warnings: list[str] = []
    if original_size[0] < 350 or original_size[1] < 250:
        warnings.append(
            f"Page {page_number}: Low image resolution ({original_size[0]}x{original_size[1]} px)."
        )
    if dynamic_range < 10.0 and contrast < 5.0:
        warnings.append(
            f"Page {page_number}: Image appears nearly blank or uniform."
        )
    elif dynamic_range < 70.0:
        warnings.append(
            f"Page {page_number}: Low contrast detected; enhancement applied."
        )
    if sharpness < 35.0 and dynamic_range >= 10.0:
        warnings.append(
            f"Page {page_number}: Image appears blurry or soft."
        )

    processed, was_upscaled = _upscale_if_small(gray)

    # Mildly enhance local contrast only on dim or washed-out scans.
    contrast_enhanced = False
    if dynamic_range < 95.0 or brightness < 140.0:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed = clahe.apply(processed)
        contrast_enhanced = True

    should_threshold = False
    if apply_threshold is True:
        should_threshold = True
    elif apply_threshold == "auto":
        # Apply adaptive thresholding on dim/uneven lighting scans, while keeping
        # already bright high-contrast documents in clean grayscale to avoid eroding thin strokes.
        should_threshold = (dynamic_range < 110.0 or brightness < 150.0) and dynamic_range >= 10.0

    if should_threshold:
        denoised = cv2.GaussianBlur(processed, (3, 3), 0)
        processed = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )

    proc_h, proc_w = processed.shape[:2]
    quality_metrics = {
        "original_width": original_size[0],
        "original_height": original_size[1],
        "processed_width": int(proc_w),
        "processed_height": int(proc_h),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "dynamic_range": round(dynamic_range, 2),
        "sharpness": round(sharpness, 2),
        "was_downscaled": was_downscaled,
        "was_upscaled": was_upscaled,
        "contrast_enhanced": contrast_enhanced,
        "threshold_applied": should_threshold,
        "low_quality_warning": len(warnings) > 0,
    }

    return PreprocessedImage(
        page_number=page_number,
        original_size=original_size,
        processed_size=(int(proc_w), int(proc_h)),
        image_array=processed,
        quality_metrics=quality_metrics,
        warnings=warnings,
    )
