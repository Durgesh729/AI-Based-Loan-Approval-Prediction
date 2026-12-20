"""PDF inspection and page-to-image rendering utilities using PyMuPDF."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .upload import detect_signature_kind


class PDFProcessingError(Exception):
    """Raised when a PDF file cannot be opened or rendered cleanly."""


@dataclass(frozen=True)
class RenderedPage:
    """Single PDF page rendered into an RGB Pillow image."""

    page_number: int
    image: Image.Image
    width: int
    height: int


def detect_file_type(file_path: Path) -> str:
    """Determine whether a stored file is a 'pdf' or 'image' using header bytes."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Document not found at {file_path}")

    with file_path.open("rb") as fh:
        header = fh.read(16)

    sig = detect_signature_kind(header)
    if sig == "pdf":
        return "pdf"
    if sig in {"jpeg", "png"}:
        return "image"

    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return "pdf"
    if ext in {".jpg", ".jpeg", ".png"}:
        return "image"

    raise PDFProcessingError(f"Unsupported file format for processing: {file_path.name}")


def render_pdf_to_images(
    pdf_path: Path,
    dpi: int = 200,
    max_pages: int = 20,
) -> tuple[list[RenderedPage], list[str]]:
    """Convert single- or multi-page PDF files into RGB images using PyMuPDF."""
    if not pdf_path.is_file():
        raise PDFProcessingError(f"PDF file not found: {pdf_path.name}")

    try:
        import pymupdf
    except ImportError as exc:
        raise PDFProcessingError(
            "PyMuPDF is required for PDF processing."
        ) from exc

    warnings: list[str] = []
    rendered_pages: list[RenderedPage] = []

    try:
        with pymupdf.open(pdf_path) as doc:
            if doc.needs_pass:
                raise PDFProcessingError(
                    "Password-protected PDFs cannot be processed."
                )
            if doc.page_count == 0:
                raise PDFProcessingError("PDF contains zero pages.")

            pages_to_render = min(doc.page_count, max_pages)
            if doc.page_count > max_pages:
                warnings.append(
                    f"PDF has {doc.page_count} pages; processed the first {max_pages} pages."
                )

            for idx in range(pages_to_render):
                page = doc.load_page(idx)
                pix = page.get_pixmap(dpi=dpi, alpha=False)
                pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                rendered_pages.append(
                    RenderedPage(
                        page_number=idx + 1,
                        image=pil_img,
                        width=pix.width,
                        height=pix.height,
                    )
                )
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise PDFProcessingError(
            f"Failed to read PDF '{pdf_path.name}': {exc}"
        ) from exc

    return rendered_pages, warnings


def render_pdf_preview_png(
    pdf_path: Path,
    page_number: int = 1,
    dpi: int = 140,
) -> bytes:
    """Render a single PDF page to PNG bytes for secure UI preview."""
    try:
        import pymupdf
    except ImportError as exc:
        raise PDFProcessingError("PyMuPDF is required for PDF preview.") from exc

    try:
        with pymupdf.open(pdf_path) as doc:
            if doc.page_count == 0:
                raise PDFProcessingError("PDF contains zero pages.")
            bounded_page = max(1, min(page_number, doc.page_count)) - 1
            pix = doc.load_page(bounded_page).get_pixmap(dpi=dpi, alpha=False)
            return pix.tobytes("png")
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise PDFProcessingError(f"Failed to render PDF preview: {exc}") from exc
