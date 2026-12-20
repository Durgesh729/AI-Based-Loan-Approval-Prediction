"""Secure document upload validation and private temporary storage helpers."""

from dataclasses import dataclass
import io
from pathlib import Path
import re
import uuid

from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
DEFAULT_UPLOAD_DIR = Path(__file__).resolve().parents[2] / "outputs" / "uploads"
UUID_HEX_PATTERN = re.compile(r"^[a-f0-9]{32}$")

EXTENSION_MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}


class DocumentUploadError(Exception):
    """Raised when an uploaded document fails validation or integrity checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class UploadedDocument:
    """Metadata describing a validated and privately stored upload."""

    document_id: str
    original_filename: str
    extension: str
    media_type: str
    file_kind: str
    file_size: int
    stored_path: Path


def sanitize_filename(filename: str | None) -> str:
    """Strip directory paths and unsafe characters from a user-supplied filename."""
    if not filename:
        return "document"
    basename = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", basename).strip("._")
    return cleaned or "document"


def detect_signature_kind(content: bytes) -> str | None:
    """Identify PDF, JPEG, or PNG format from file magic bytes."""
    if content.startswith(b"%PDF-"):
        return "pdf"
    if content.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    return None


def _validate_image_bytes(content: bytes) -> None:
    """Verify image readability so corrupted or truncated files are rejected early."""
    try:
        with Image.open(io.BytesIO(content)) as img:
            img.verify()
        with Image.open(io.BytesIO(content)) as img:
            img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise DocumentUploadError(
            "The uploaded image appears corrupted or unreadable.",
            status_code=422,
        ) from exc


def _validate_pdf_bytes(content: bytes) -> None:
    """Verify PDF readability and non-empty page structure using PyMuPDF."""
    try:
        import pymupdf
    except ImportError as exc:
        raise DocumentUploadError(
            "PDF processing library (PyMuPDF) is not installed on the server.",
            status_code=500,
        ) from exc

    try:
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            if doc.needs_pass:
                raise DocumentUploadError(
                    "Password-protected PDFs are not supported. Please upload an unlocked PDF.",
                    status_code=422,
                )
            if doc.page_count == 0:
                raise DocumentUploadError(
                    "The uploaded PDF contains zero pages.",
                    status_code=422,
                )
    except DocumentUploadError:
        raise
    except Exception as exc:
        raise DocumentUploadError(
            "The uploaded PDF appears corrupted or unreadable.",
            status_code=422,
        ) from exc


def validate_and_store_upload(
    filename: str | None,
    content: bytes,
    upload_dir: Path | None = None,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> UploadedDocument:
    """Validate uploaded bytes and store privately under a randomized UUID filename."""
    safe_name = sanitize_filename(filename)
    extension = Path(safe_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise DocumentUploadError(
            f"Unsupported file type '{extension or 'unknown'}'. "
            "Please upload a PDF, JPG, JPEG, or PNG file.",
            status_code=415,
        )

    if not content:
        raise DocumentUploadError(
            "The uploaded file is empty (0 bytes).",
            status_code=400,
        )

    if len(content) > max_size_bytes:
        limit_mb = round(max_size_bytes / (1024 * 1024), 1)
        raise DocumentUploadError(
            f"File exceeds the maximum allowed size of {limit_mb} MB.",
            status_code=413,
        )

    signature_kind = detect_signature_kind(content)
    expected_kind = "pdf" if extension == ".pdf" else ("png" if extension == ".png" else "jpeg")
    if signature_kind != expected_kind:
        raise DocumentUploadError(
            f"File content does not match the '{extension}' extension.",
            status_code=415,
        )

    if expected_kind == "pdf":
        _validate_pdf_bytes(content)
        file_kind = "pdf"
    else:
        _validate_image_bytes(content)
        file_kind = "image"

    target_dir = upload_dir or DEFAULT_UPLOAD_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    document_id = uuid.uuid4().hex
    stored_path = target_dir / f"{document_id}{extension}"
    stored_path.write_bytes(content)

    return UploadedDocument(
        document_id=document_id,
        original_filename=safe_name,
        extension=extension,
        media_type=EXTENSION_MEDIA_TYPES[extension],
        file_kind=file_kind,
        file_size=len(content),
        stored_path=stored_path,
    )


def get_stored_document_path(
    document_id: str,
    upload_dir: Path | None = None,
) -> tuple[Path, str]:
    """Safely look up a privately stored document by UUID without allowing path traversal."""
    if not UUID_HEX_PATTERN.match(document_id):
        raise DocumentUploadError("Invalid document identifier.", status_code=400)

    target_dir = upload_dir or DEFAULT_UPLOAD_DIR
    if not target_dir.is_dir():
        raise DocumentUploadError("Uploaded document not found.", status_code=404)

    for ext in ALLOWED_EXTENSIONS:
        candidate = target_dir / f"{document_id}{ext}"
        if candidate.is_file():
            return candidate, EXTENSION_MEDIA_TYPES[ext]

    raise DocumentUploadError("Uploaded document not found.", status_code=404)
