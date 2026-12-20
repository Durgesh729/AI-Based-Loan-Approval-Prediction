"""Server-side workflow session store with strict step-order verification and cleanup."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import time
from typing import Any, Literal
import uuid

from pydantic import BaseModel, Field

from modules.document_processing import (
    DocumentType,
    mask_account_number,
    mask_pan_number,
)

StepKey = Literal["salary_slip", "bank_statement", "pan_card"]

WORKFLOW_STEPS: tuple[StepKey, ...] = ("salary_slip", "bank_statement", "pan_card")

STEP_TO_DOC_TYPE: dict[StepKey, DocumentType] = {
    "salary_slip": "Salary Slip",
    "bank_statement": "Bank Statement",
    "pan_card": "PAN Card",
}

SESSION_COOKIE_NAME = "loan_workflow_session"
SESSION_TTL_SECONDS = 6 * 3600
UUID_HEX_PATTERN = re.compile(r"^[a-f0-9]{32}$")

DEFAULT_BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SESSIONS_DIR = DEFAULT_BASE_DIR / "outputs" / "sessions"
DEFAULT_UPLOADS_DIR = DEFAULT_BASE_DIR / "outputs" / "uploads"
DEFAULT_EXTRACTED_DIR = DEFAULT_BASE_DIR / "outputs" / "extracted_text"
DEFAULT_STRUCTURED_DIR = DEFAULT_BASE_DIR / "outputs" / "structured_data"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(dt: datetime) -> str:
    return dt.isoformat()


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        parsed = datetime.fromisoformat(ts)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except ValueError:
        return None


class StepSessionState(BaseModel):
    """Server-side state for one sequential verification step."""

    step: StepKey
    expected_document_type: DocumentType
    document_id: str | None = None
    linked_document_ids: list[str] = Field(default_factory=list)
    filename: str | None = None
    file_kind: str | None = None
    page_count: int = 1
    verified: bool = False
    verified_at: str | None = None
    classification: dict[str, Any] | None = None
    structured_data: dict[str, Any] | None = None
    fields: dict[str, Any] = Field(default_factory=dict)
    transactions: list[dict[str, Any]] = Field(default_factory=list)
    readiness: dict[str, Any] | None = None


class WorkflowApplicationRecord(BaseModel):
    """Server-side loan application state derived from verified documents plus user inputs."""

    prefilled: dict[str, Any] = Field(default_factory=dict)
    user_inputs: dict[str, Any] = Field(default_factory=dict)
    computed_metrics: dict[str, Any] = Field(default_factory=dict)
    prefill_edited_fields: list[str] = Field(default_factory=list)
    submitted: bool = False
    submitted_at: str | None = None
    submission_status: str | None = None
    prediction: dict[str, Any] | None = None


class WorkflowSession(BaseModel):
    """Persistent server-side session linking document verification steps to loan application."""

    session_id: str
    created_at: str
    updated_at: str
    expires_at: str
    steps: dict[StepKey, StepSessionState]
    application: WorkflowApplicationRecord = Field(default_factory=WorkflowApplicationRecord)


def _new_empty_session(ttl_seconds: int = SESSION_TTL_SECONDS) -> WorkflowSession:
    now = _utc_now()
    return WorkflowSession(
        session_id=uuid.uuid4().hex,
        created_at=_iso_utc(now),
        updated_at=_iso_utc(now),
        expires_at=_iso_utc(now + timedelta(seconds=ttl_seconds)),
        steps={
            step: StepSessionState(
                step=step,
                expected_document_type=STEP_TO_DOC_TYPE[step],
            )
            for step in WORKFLOW_STEPS
        },
        application=WorkflowApplicationRecord(),
    )


def _session_file(session_dir: Path, session_id: str) -> Path:
    if not UUID_HEX_PATTERN.match(session_id):
        raise ValueError("Invalid workflow session identifier.")
    return session_dir / f"{session_id}.json"


def _delete_document_artifacts(
    document_ids: list[str],
    uploads_dir: Path,
    extracted_dir: Path,
    structured_dir: Path,
) -> int:
    removed = 0
    for doc_id in set(document_ids):
        if not UUID_HEX_PATTERN.match(doc_id):
            continue
        for target_dir in (uploads_dir, extracted_dir, structured_dir):
            if target_dir.is_dir():
                for candidate in target_dir.glob(f"{doc_id}.*"):
                    try:
                        candidate.unlink()
                        removed += 1
                    except OSError:
                        pass
    return removed


def cleanup_expired_sessions(
    session_dir: Path | None = None,
    uploads_dir: Path | None = None,
    extracted_dir: Path | None = None,
    structured_dir: Path | None = None,
) -> int:
    """Remove expired workflow sessions and their private document artifacts."""
    s_dir = session_dir or DEFAULT_SESSIONS_DIR
    if not s_dir.is_dir():
        return 0

    u_dir = uploads_dir or DEFAULT_UPLOADS_DIR
    e_dir = extracted_dir or DEFAULT_EXTRACTED_DIR
    st_dir = structured_dir or DEFAULT_STRUCTURED_DIR
    now = _utc_now()
    cleaned = 0

    for path in s_dir.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            exp = _parse_iso(payload.get("expires_at"))
            if exp is not None and exp > now:
                continue
            doc_ids: list[str] = []
            for step_data in (payload.get("steps") or {}).values():
                if isinstance(step_data, dict):
                    if step_data.get("document_id"):
                        doc_ids.append(step_data["document_id"])
                    doc_ids.extend(step_data.get("linked_document_ids") or [])
            _delete_document_artifacts(doc_ids, u_dir, e_dir, st_dir)
            path.unlink(missing_ok=True)
            cleaned += 1
        except Exception:
            # Remove corrupted session JSON older than TTL using mtime fallback.
            try:
                if (time.time() - path.stat().st_mtime) > SESSION_TTL_SECONDS:
                    path.unlink(missing_ok=True)
                    cleaned += 1
            except OSError:
                pass
    return cleaned


def load_or_create_session(
    session_id: str | None = None,
    session_dir: Path | None = None,
    ttl_seconds: int = SESSION_TTL_SECONDS,
) -> tuple[WorkflowSession, bool]:
    """Load an existing non-expired server-side session or create a new one."""
    s_dir = session_dir or DEFAULT_SESSIONS_DIR
    s_dir.mkdir(parents=True, exist_ok=True)

    if session_id and UUID_HEX_PATTERN.match(session_id):
        path = _session_file(s_dir, session_id)
        if path.is_file():
            try:
                loaded = WorkflowSession.model_validate_json(path.read_text(encoding="utf-8"))
                exp = _parse_iso(loaded.expires_at)
                if exp is None or exp > _utc_now():
                    return loaded, False
            except Exception:
                pass

    created = _new_empty_session(ttl_seconds=ttl_seconds)
    save_session(created, session_dir=s_dir, ttl_seconds=ttl_seconds)
    return created, True


def save_session(
    session: WorkflowSession,
    session_dir: Path | None = None,
    ttl_seconds: int = SESSION_TTL_SECONDS,
) -> WorkflowSession:
    """Persist workflow session server-side with refreshed timestamps."""
    s_dir = session_dir or DEFAULT_SESSIONS_DIR
    s_dir.mkdir(parents=True, exist_ok=True)
    now = _utc_now()
    session.updated_at = _iso_utc(now)
    session.expires_at = _iso_utc(now + timedelta(seconds=ttl_seconds))

    path = _session_file(s_dir, session.session_id)
    path.write_text(session.model_dump_json(indent=2), encoding="utf-8")
    return session


def reset_session_and_cleanup(
    session_id: str | None,
    session_dir: Path | None = None,
    uploads_dir: Path | None = None,
    extracted_dir: Path | None = None,
    structured_dir: Path | None = None,
) -> WorkflowSession:
    """Delete an active session and its uploaded/processed artifacts, returning a fresh session."""
    s_dir = session_dir or DEFAULT_SESSIONS_DIR
    u_dir = uploads_dir or DEFAULT_UPLOADS_DIR
    e_dir = extracted_dir or DEFAULT_EXTRACTED_DIR
    st_dir = structured_dir or DEFAULT_STRUCTURED_DIR

    if session_id and UUID_HEX_PATTERN.match(session_id):
        path = _session_file(s_dir, session_id)
        if path.is_file():
            try:
                old = WorkflowSession.model_validate_json(path.read_text(encoding="utf-8"))
                doc_ids: list[str] = []
                for step_rec in old.steps.values():
                    if step_rec.document_id:
                        doc_ids.append(step_rec.document_id)
                    doc_ids.extend(step_rec.linked_document_ids)
                _delete_document_artifacts(doc_ids, u_dir, e_dir, st_dir)
            except Exception:
                pass
            path.unlink(missing_ok=True)

    fresh = _new_empty_session()
    save_session(fresh, session_dir=s_dir)
    return fresh


def is_step_unlocked(session: WorkflowSession, step: StepKey | Literal["loan_application"]) -> bool:
    """Check whether prior sequential verification requirements are satisfied."""
    if step == "salary_slip":
        return True
    if step == "bank_statement":
        return session.steps["salary_slip"].verified
    if step == "pan_card":
        return (
            session.steps["salary_slip"].verified
            and session.steps["bank_statement"].verified
        )
    if step == "loan_application":
        return all(session.steps[k].verified for k in WORKFLOW_STEPS)
    return False


def all_documents_verified(session: WorkflowSession) -> bool:
    """Return True strictly when all three required documents are verified server-side."""
    return all(session.steps[k].verified for k in WORKFLOW_STEPS)


def get_active_step_name(session: WorkflowSession) -> str:
    """Return the furthest unlocked step that still requires completion, else loan_application."""
    for step in WORKFLOW_STEPS:
        if not session.steps[step].verified:
            return step
    return "loan_application"


def invalidate_step_and_downstream(session: WorkflowSession, from_step: StepKey) -> None:
    """Mark a re-uploaded/modified step unverified and clear submitted status."""
    session.steps[from_step].verified = False
    session.steps[from_step].verified_at = None
    session.application.submitted = False
    session.application.submitted_at = None
    session.application.submission_status = None
    session.application.prediction = None

    start_idx = WORKFLOW_STEPS.index(from_step)
    # Downstream steps remain unusable while any prerequisite step is unverified;
    # if a user re-uploads an earlier document, require re-confirming downstream review.
    for downstream_step in WORKFLOW_STEPS[start_idx + 1 :]:
        if session.steps[downstream_step].verified:
            session.steps[downstream_step].verified = False
            session.steps[downstream_step].verified_at = None


def _sanitize_fields_for_ui(step: StepKey, fields: dict[str, Any], readiness: dict[str, Any] | None) -> dict[str, Any]:
    """Strip raw source OCR snippets from UI workflow payloads and mask sensitive PAN/bank values."""
    field_states = (readiness or {}).get("field_states") or {}
    sanitized: dict[str, Any] = {}
    for field_name, meta in fields.items():
        if not isinstance(meta, dict):
            continue
        state = field_states.get(field_name) or {}
        val = meta.get("value")
        is_masked = False
        if step == "pan_card" and field_name == "pan_number" and isinstance(val, str) and val.strip():
            if state.get("display_status") == "Valid" or meta.get("validation_status") == "Valid":
                val = mask_pan_number(val)
                is_masked = True
        elif step == "bank_statement" and field_name == "account_number_masked" and isinstance(val, str) and val.strip():
            val = mask_account_number(val)
            is_masked = True

        sanitized[field_name] = {
            "value": val,
            "ocr_confidence": meta.get("ocr_confidence"),
            "extraction_status": meta.get("extraction_status", "missing"),
            "validation_status": meta.get("validation_status", "Needs Review"),
            "display_status": state.get("display_status") or meta.get("validation_status", "Needs Review"),
            "required": bool(state.get("required", False)),
            "validation_message": state.get("message") or meta.get("validation_message"),
            "is_masked": is_masked,
        }
    return sanitized


def _sanitize_structured_summary(step: StepKey, structured_data: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return masked summary dictionary safe for client review without exposing raw PAN/account."""
    if not structured_data:
        return None
    summary = dict(structured_data)
    if step == "pan_card":
        raw_pan = summary.pop("pan_number", None)
        masked = summary.get("pan_number_masked") or mask_pan_number(raw_pan)
        summary["pan_number_masked"] = masked
    elif step == "bank_statement":
        raw_acc = summary.get("account_number_masked")
        if raw_acc:
            summary["account_number_masked"] = mask_account_number(str(raw_acc))
        # Omit full transaction array from compact summary unless needed in step detail.
        summary["transaction_count"] = len(summary.get("transactions") or [])
        summary.pop("transactions", None)
    return summary


def build_public_workflow_state(session: WorkflowSession) -> dict[str, Any]:
    """Construct the client-safe workflow state payload without raw OCR text or unmasked PAN."""
    steps_payload: dict[str, Any] = {}
    for idx, step in enumerate(WORKFLOW_STEPS, start=1):
        rec = session.steps[step]
        unlocked = is_step_unlocked(session, step)
        steps_payload[step] = {
            "step_number": idx,
            "step": step,
            "expected_document_type": rec.expected_document_type,
            "unlocked": unlocked,
            "verified": rec.verified,
            "verified_at": rec.verified_at,
            "has_document": rec.document_id is not None,
            "document_id": rec.document_id,
            "filename": rec.filename,
            "file_kind": rec.file_kind,
            "page_count": rec.page_count,
            "preview_image_url": (
                f"/api/documents/preview/{rec.document_id}/page/1"
                if rec.document_id
                else None
            ),
            "classification": rec.classification,
            "structured_summary": _sanitize_structured_summary(step, rec.structured_data),
            "fields": _sanitize_fields_for_ui(step, rec.fields, rec.readiness),
            "transactions": rec.transactions if step == "bank_statement" else [],
            "readiness": rec.readiness,
        }

    loan_unlocked = is_step_unlocked(session, "loan_application")
    return {
        "session_id": session.session_id,
        "active_step": get_active_step_name(session),
        "all_documents_verified": loan_unlocked,
        "loan_application_unlocked": loan_unlocked,
        "prediction_enabled": True,
        "risk_grading_enabled": True,
        "steps": steps_payload,
        "application": session.application.model_dump() if loan_unlocked else {
            "prefilled": {},
            "user_inputs": {},
            "computed_metrics": {},
            "prefill_edited_fields": [],
            "submitted": False,
            "submitted_at": None,
            "submission_status": None,
            "prediction": None,
        },
    }
