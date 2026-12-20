"""Standalone EasyOCR text extraction module (strictly separated from NLP/extraction)."""

from dataclasses import asdict, dataclass
from functools import lru_cache
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np

from .image_processor import PreprocessedImage, load_image, preprocess_image_for_ocr
from .pdf_processor import detect_file_type, render_pdf_to_images

LOW_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_OCR_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "easyocr"
OCR_BATCH_SIZE = 16
OCR_MAX_CANVAS_SIZE = 1800
OCR_MIN_CANVAS_SIZE = 1280
_READER_LOCK = threading.Lock()


class OCREngineError(Exception):
    """Raised when EasyOCR fails to initialize or process an input image."""


@dataclass(frozen=True)
class OCRDetection:
    """Single OCR line/word detection with text, confidence, and bounding box."""

    text: str
    confidence: float
    bbox: list[list[int]]
    page_number: int


@dataclass(frozen=True)
class OCRPageResult:
    """OCR output for one document page."""

    page_number: int
    text: str
    average_confidence: float
    detection_count: int
    detections: list[OCRDetection]
    quality_metrics: dict[str, Any]
    warnings: list[str]


@dataclass(frozen=True)
class OCRDocumentResult:
    """Aggregated OCR output across all pages of an uploaded document."""

    raw_text: str
    average_confidence: float
    page_count: int
    total_detections: int
    low_confidence_warning: bool
    pages: list[OCRPageResult]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert the OCR result dataclass tree into JSON-serializable primitives."""
        return asdict(self)


@lru_cache(maxsize=2)
def _build_cached_reader(
    languages: tuple[str, ...],
    gpu: bool,
) -> Any:
    try:
        import easyocr
        import torch
    except ImportError as exc:
        raise OCREngineError(
            "EasyOCR is not installed. Run 'pip install easyocr' to enable OCR."
        ) from exc

    if not gpu:
        # Cap PyTorch CPU threads at 4 to prevent SMT/OpenMP contention on CRNN/LSTM inference.
        cpu_count = os.cpu_count() or 4
        target_threads = max(1, min(4, cpu_count))
        try:
            torch.set_num_threads(target_threads)
        except Exception:
            pass

    model_dir = Path(os.getenv("EASYOCR_MODEL_DIR", str(DEFAULT_OCR_CACHE_DIR)))
    user_net_dir = model_dir / "user_network"
    try:
        model_dir.mkdir(parents=True, exist_ok=True)
        user_net_dir.mkdir(parents=True, exist_ok=True)
        return easyocr.Reader(
            list(languages),
            gpu=gpu,
            quantize=False,
            model_storage_directory=str(model_dir),
            user_network_directory=str(user_net_dir),
            verbose=False,
        )
    except Exception as exc:
        raise OCREngineError(
            f"Failed to initialize EasyOCR reader: {exc}"
        ) from exc


def get_ocr_reader(
    languages: tuple[str, ...] = ("en",),
    gpu: bool = False,
) -> Any:
    """Initialize and cache a reusable EasyOCR Reader instance in a thread-safe manner."""
    with _READER_LOCK:
        return _build_cached_reader(languages, gpu)


def extract_text_from_image(
    image_array: np.ndarray,
    page_number: int = 1,
    reader: Any | None = None,
    quality_metrics: dict[str, Any] | None = None,
    initial_warnings: list[str] | None = None,
) -> OCRPageResult:
    """Run EasyOCR on a single preprocessed image array and return text, confidence, and boxes."""
    if image_array is None or not isinstance(image_array, np.ndarray) or image_array.size == 0:
        raise OCREngineError(f"Page {page_number}: Empty or invalid image array passed to OCR.")

    active_reader = reader or get_ocr_reader()
    page_warnings = list(initial_warnings or [])

    try:
        canvas_size = min(
            OCR_MAX_CANVAS_SIZE,
            max(OCR_MIN_CANVAS_SIZE, int(max(image_array.shape[:2]))),
        )
        raw_results = active_reader.readtext(
            image_array,
            detail=1,
            paragraph=False,
            batch_size=OCR_BATCH_SIZE,
            canvas_size=canvas_size,
        )
    except Exception as exc:
        raise OCREngineError(
            f"EasyOCR failed on page {page_number}: {exc}"
        ) from exc

    detections: list[OCRDetection] = []
    lines: list[str] = []
    confidences: list[float] = []

    for item in raw_results:
        if len(item) != 3:
            continue
        raw_box, raw_text, raw_conf = item
        cleaned_text = str(raw_text).strip()
        if not cleaned_text:
            continue

        conf_val = round(max(0.0, min(1.0, float(raw_conf))), 4)
        bbox_int = [[int(round(pt[0])), int(round(pt[1]))] for pt in raw_box]

        detections.append(
            OCRDetection(
                text=cleaned_text,
                confidence=conf_val,
                bbox=bbox_int,
                page_number=page_number,
            )
        )
        lines.append(cleaned_text)
        confidences.append(conf_val)

    avg_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0
    if not detections:
        page_warnings.append(f"Page {page_number}: No readable text detected.")
    elif avg_conf < LOW_CONFIDENCE_THRESHOLD:
        page_warnings.append(
            f"Page {page_number}: Low OCR confidence ({round(avg_conf * 100, 1)}%). "
            "Verify extracted text carefully."
        )

    return OCRPageResult(
        page_number=page_number,
        text="\n".join(lines),
        average_confidence=avg_conf,
        detection_count=len(detections),
        detections=detections,
        quality_metrics=dict(quality_metrics or {}),
        warnings=page_warnings,
    )


def extract_text_from_pages(
    preprocessed_pages: list[PreprocessedImage],
    reader: Any | None = None,
) -> OCRDocumentResult:
    """Run EasyOCR across one or more preprocessed pages and aggregate confidence & raw text."""
    if not preprocessed_pages:
        raise OCREngineError("No pages were provided for OCR processing.")

    active_reader = reader or get_ocr_reader()
    page_results: list[OCRPageResult] = []
    all_warnings: list[str] = []
    weighted_conf_sum = 0.0
    total_detections = 0

    for page in preprocessed_pages:
        page_res = extract_text_from_image(
            image_array=page.image_array,
            page_number=page.page_number,
            reader=active_reader,
            quality_metrics=page.quality_metrics,
            initial_warnings=page.warnings,
        )
        page_results.append(page_res)
        all_warnings.extend(page_res.warnings)
        weighted_conf_sum += page_res.average_confidence * page_res.detection_count
        total_detections += page_res.detection_count

    if len(page_results) == 1:
        combined_text = page_results[0].text
    else:
        combined_text = "\n\n".join(
            f"--- Page {p.page_number} ---\n{p.text}" if p.text else f"--- Page {p.page_number} ---\n[No text detected]"
            for p in page_results
        )

    avg_doc_conf = (
        round(weighted_conf_sum / total_detections, 4)
        if total_detections > 0
        else 0.0
    )
    low_conf = total_detections == 0 or avg_doc_conf < LOW_CONFIDENCE_THRESHOLD
    if total_detections == 0:
        all_warnings.append("Document OCR completed, but no readable text was found.")

    # Deduplicate warnings while preserving order.
    unique_warnings = list(dict.fromkeys(all_warnings))

    return OCRDocumentResult(
        raw_text=combined_text,
        average_confidence=avg_doc_conf,
        page_count=len(page_results),
        total_detections=total_detections,
        low_confidence_warning=low_conf,
        pages=page_results,
        warnings=unique_warnings,
    )


def run_ocr_on_document(
    file_path: Path,
    file_kind: str | None = None,
    reader: Any | None = None,
    apply_threshold: bool | str = "auto",
) -> OCRDocumentResult:
    """Process a stored PDF or image end-to-end through preprocessing and EasyOCR."""
    detected_kind = file_kind or detect_file_type(file_path)
    doc_warnings: list[str] = []
    preprocessed_pages: list[PreprocessedImage] = []

    if detected_kind == "pdf":
        rendered_pages, pdf_warnings = render_pdf_to_images(file_path)
        doc_warnings.extend(pdf_warnings)
        for page in rendered_pages:
            preprocessed_pages.append(
                preprocess_image_for_ocr(
                    page.image,
                    page_number=page.page_number,
                    apply_threshold=apply_threshold,
                )
            )
    elif detected_kind == "image":
        pil_img = load_image(file_path)
        preprocessed_pages.append(
            preprocess_image_for_ocr(
                pil_img,
                page_number=1,
                apply_threshold=apply_threshold,
            )
        )
    else:
        raise OCREngineError(f"Unsupported document kind: {detected_kind}")

    ocr_result = extract_text_from_pages(preprocessed_pages, reader=reader)
    if doc_warnings:
        merged_warnings = list(dict.fromkeys(doc_warnings + ocr_result.warnings))
        return OCRDocumentResult(
            raw_text=ocr_result.raw_text,
            average_confidence=ocr_result.average_confidence,
            page_count=ocr_result.page_count,
            total_detections=ocr_result.total_detections,
            low_confidence_warning=ocr_result.low_confidence_warning,
            pages=ocr_result.pages,
            warnings=merged_warnings,
        )
    return ocr_result
