from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import threading
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from modules.document_processing import (
    BankTransaction,
    DocumentClassificationResult,
    DocumentType,
    DocumentUploadError,
    ExtractedField,
    ImageProcessingError,
    OCREngineError,
    PDFProcessingError,
    apply_manual_classification_override,
    classify_document,
    evaluate_workflow_step_readiness,
    extract_and_validate_document,
    get_ocr_reader,
    get_stored_document_path,
    mask_account_number,
    mask_pan_number,
    render_pdf_preview_png,
    revalidate_manual_edits,
    run_ocr_on_document,
    validate_and_store_upload,
    validate_extraction,
)
from modules.loan_prediction import (
    load_artifacts,
    predict_loan_application,
    predict_loan_with_reason,
)
from modules.workflow import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    STEP_TO_DOC_TYPE,
    SUPPORTED_HOME_OWNERSHIP,
    SUPPORTED_LOAN_INTENTS,
    WORKFLOW_STEPS,
    StepKey,
    WorkflowSession,
    all_documents_verified,
    build_prefilled_application_data,
    build_public_workflow_state,
    cleanup_expired_sessions,
    compute_balance_coverage_ratio,
    compute_loan_to_income_ratio,
    evaluate_risk_grade,
    invalidate_step_and_downstream,
    is_step_unlocked,
    load_or_create_session,
    reset_session_and_cleanup,
    save_session,
)
from modules.workflow.session_store import UUID_HEX_PATTERN, _iso_utc, _utc_now

# =========================================
# CREATE FASTAPI APP
# =========================================

def _warmup_ocr_reader_safely() -> None:
    """Pre-load EasyOCR and warm CPU inference kernels at server startup without blocking HTTP readiness."""
    try:
        import numpy as np

        reader = get_ocr_reader()
        reader.readtext(
            np.full((96, 256), 255, dtype=np.uint8),
            detail=0,
            paragraph=False,
            canvas_size=256,
        )
    except Exception:
        pass


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    threading.Thread(
        target=_warmup_ocr_reader_safely,
        daemon=True,
        name="easyocr-warmup",
    ).start()
    yield


app = FastAPI(
    title="FinCredix — AI Loan Approval & Document Intelligence",
    lifespan=_app_lifespan,
)

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "outputs" / "uploads"
EXTRACTED_TEXT_DIR = BASE_DIR / "outputs" / "extracted_text"
STRUCTURED_DATA_DIR = BASE_DIR / "outputs" / "structured_data"
SESSIONS_DIR = BASE_DIR / "outputs" / "sessions"

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# =========================================
# LOAD MODEL & ENCODERS ONCE AT STARTUP
# =========================================

loan_artifacts = load_artifacts()
cleanup_expired_sessions(
    session_dir=SESSIONS_DIR,
    uploads_dir=UPLOADS_DIR,
    extracted_dir=EXTRACTED_TEXT_DIR,
    structured_dir=STRUCTURED_DATA_DIR,
)


def _app_env() -> str:
    return os.getenv("LOAN_APP_ENV", "production").strip().lower()


def _is_legacy_dev_predict_enabled() -> bool:
    """Allow unverified benchmark-scale prediction strictly in isolated tests or explicit non-prod dev."""
    if getattr(app.state, "allow_legacy_usd_predict_for_test", False) is True:
        return True
    if _app_env() == "production":
        return False
    return os.getenv("LOAN_ALLOW_UNVERIFIED_DEV_PREDICT", "false").strip().lower() == "true"


# =========================================
# INPUT DATA MODELS
# =========================================


class LoanData(BaseModel):
    id: int
    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_cred_hist_length: int


class ReextractRequest(BaseModel):
    document_id: str
    document_type: DocumentType


class ManualValidationRequest(BaseModel):
    document_id: str
    document_type: DocumentType
    edited_fields: dict[str, Any] = Field(default_factory=dict)
    transactions: list[dict[str, Any]] = Field(default_factory=list)


class WorkflowRevalidateRequest(BaseModel):
    document_type: DocumentType | None = None
    edited_fields: dict[str, Any] = Field(default_factory=dict)
    transactions: list[dict[str, Any]] | None = None


class WorkflowSaveRequest(BaseModel):
    edited_fields: dict[str, Any] | None = None
    transactions: list[dict[str, Any]] | None = None


class PrefillCorrectionRequest(BaseModel):
    applicant_name: str | None = None
    date_of_birth: str | None = None
    net_salary: float | str | None = None
    gross_salary: float | str | None = None
    deductions: float | str | None = None
    payment_frequency: str | None = None
    employer_name: str | None = None


class WorkflowApplicationSubmitRequest(BaseModel):
    person_home_ownership: str
    loan_amnt: float
    loan_intent: str
    person_emp_length: float
    cb_person_cred_hist_length: int


class WorkflowGradePreviewRequest(BaseModel):
    loan_amnt: float
    person_emp_length: float
    cb_person_cred_hist_length: int


def _resolve_workflow_session(request: Request) -> tuple[WorkflowSession, bool]:
    raw_sid = request.cookies.get(SESSION_COOKIE_NAME) or request.headers.get("X-Workflow-Session")
    return load_or_create_session(raw_sid, session_dir=SESSIONS_DIR)


def _workflow_json_response(
    payload: dict[str, Any],
    session: WorkflowSession,
    status_code: int = 200,
) -> JSONResponse:
    response = JSONResponse(status_code=status_code, content=payload)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session.session_id,
        httponly=True,
        samesite="lax",
        max_age=SESSION_TTL_SECONDS,
    )
    return response


def _require_verified_workflow_for_prediction(request: Request) -> WorkflowSession:
    raw_sid = request.cookies.get(SESSION_COOKIE_NAME) or request.headers.get("X-Workflow-Session")
    if not raw_sid or not UUID_HEX_PATTERN.match(raw_sid):
        raise HTTPException(
            status_code=403,
            detail="Document verification required. Verify Salary Slip, Bank Statement, and PAN Card first.",
        )
    session_path = SESSIONS_DIR / f"{raw_sid}.json"
    if not session_path.is_file():
        raise HTTPException(
            status_code=403,
            detail="Workflow session not found or expired. Verify all three documents first.",
        )
    session, created = load_or_create_session(raw_sid, session_dir=SESSIONS_DIR)
    if created or not all_documents_verified(session):
        raise HTTPException(
            status_code=403,
            detail="All three documents (Salary Slip, Bank Statement, PAN Card) must be verified before prediction.",
        )
    return session


# =========================================
# HOME ROUTE
# =========================================


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )


@app.get("/prediction-result", response_class=HTMLResponse)
def prediction_result_page(request: Request):
    """Render the dedicated premium loan prediction result page for the active session."""
    session, _ = _resolve_workflow_session(request)
    if not all_documents_verified(session) or not session.application.prediction:
        return RedirectResponse(url="/", status_code=303)

    pred = session.application.prediction
    pf = session.application.prefilled or {}
    ui = session.application.user_inputs or {}
    metrics = session.application.computed_metrics or {}
    appr_pct = round(float(pred.get("approval_probability", 0.0)) * 100, 1)
    def_pct = round(float(pred.get("default_probability", 0.0)) * 100, 1)
    loan_amnt = ui.get("loan_amnt") or (pred.get("model_inputs") or {}).get("loan_amnt") or 0

    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "request": request,
            "prediction": pred.get("prediction", "Loan Decision"),
            "decision": pred.get("decision", "Approved"),
            "probability": appr_pct,
            "default_probability": def_pct,
            "status_color": pred.get("status_color", "#10b981"),
            "loan_amnt": loan_amnt,
            "currency": pred.get("currency", "INR"),
            "reason_factors": pred.get("reason_factors") or [],
            "prefilled": pf,
            "user_inputs": ui,
            "computed_metrics": metrics,
            "predicted_at": pred.get("predicted_at"),
            "is_workflow_result": True,
        },
    )


# =========================================
# EXISTING LOAN PREDICTION ROUTES
# =========================================


@app.post("/predict")
def predict_loan(request: Request, data: LoanData):
    if not _is_legacy_dev_predict_enabled():
        _require_verified_workflow_for_prediction(request)

    try:
        prediction_result = predict_loan_with_reason(
            data.model_dump(),
            loan_artifacts,
            currency="INR",
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "prediction": prediction_result["prediction"],
        "decision": prediction_result["decision"],
        "approval_probability": prediction_result["approval_probability"],
        "default_probability": prediction_result["default_probability"],
        "reason": prediction_result["reason"],
        "reason_factors": prediction_result["reason_factors"],
    }


@app.post("/predict_form")
def predict_form(
    request: Request,
    person_age: int = Form(...),
    person_income: float = Form(...),
    person_home_ownership: str = Form(...),
    person_emp_length: float = Form(...),
    loan_intent: str = Form(...),
    loan_grade: str = Form(...),
    loan_amnt: float = Form(...),
    loan_int_rate: float = Form(...),
    loan_percent_income: float = Form(...),
    cb_person_cred_hist_length: int = Form(...),
):
    if not _is_legacy_dev_predict_enabled():
        _require_verified_workflow_for_prediction(request)

    input_data = {
        "id": 11111,
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
    }

    try:
        prediction_result = predict_loan_application(input_data, loan_artifacts)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "request": request,
            "prediction": prediction_result["prediction"],
            "probability": prediction_result["probability_percentage"],
            "status_color": prediction_result["status_color"],
            "loan_amnt": loan_amnt,
        },
    )


# =========================================
# PHASE 1 & PHASE 2: DOCUMENT INTELLIGENCE HELPERS & ROUTES
# =========================================


def _persist_json(target_dir: Path, document_id: str, payload: dict[str, Any]) -> None:
    """Save processing output privately without logging sensitive fields."""
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / f"{document_id}.json"
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _load_saved_json(target_dir: Path, document_id: str) -> dict[str, Any]:
    # Reuse stored-path UUID validation to block path traversal.
    get_stored_document_path(document_id)
    json_path = target_dir / f"{document_id}.json"
    if not json_path.is_file():
        raise DocumentUploadError("Processed document record not found.", status_code=404)
    return json.loads(json_path.read_text(encoding="utf-8"))


def _build_ocr_response_payload(uploaded: Any, ocr_result: Any) -> dict[str, Any]:
    pages_payload = []
    for page in ocr_result.pages:
        pages_payload.append(
            {
                "page_number": page.page_number,
                "text": page.text,
                "average_confidence": page.average_confidence,
                "average_confidence_percent": round(page.average_confidence * 100, 2),
                "detection_count": page.detection_count,
                "quality_metrics": page.quality_metrics,
                "detections": [
                    {
                        "text": det.text,
                        "confidence": det.confidence,
                        "bbox": det.bbox,
                    }
                    for det in page.detections
                ],
                "warnings": page.warnings,
            }
        )

    return {
        "status": "success",
        "document_id": uploaded.document_id,
        "filename": uploaded.original_filename,
        "file_kind": uploaded.file_kind,
        "file_size": uploaded.file_size,
        "page_count": ocr_result.page_count,
        "preview_url": f"/api/documents/preview/{uploaded.document_id}",
        "preview_image_url": f"/api/documents/preview/{uploaded.document_id}/page/1",
        "average_confidence": ocr_result.average_confidence,
        "average_confidence_percent": round(ocr_result.average_confidence * 100, 2),
        "low_confidence_warning": ocr_result.low_confidence_warning,
        "total_detections": ocr_result.total_detections,
        "raw_text": ocr_result.raw_text,
        "pages": pages_payload,
        "warnings": ocr_result.warnings,
    }


@app.post("/api/documents/ocr")
async def process_uploaded_document_ocr(file: UploadFile = File(...)):
    """Phase 1 endpoint: validate upload, preprocess, and run standalone EasyOCR."""
    try:
        content = await file.read()
        uploaded = validate_and_store_upload(file.filename, content)
        ocr_result = await run_in_threadpool(
            run_ocr_on_document,
            uploaded.stored_path,
            file_kind=uploaded.file_kind,
        )
    except DocumentUploadError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"status": "error", "detail": exc.message},
        )
    except (PDFProcessingError, ImageProcessingError, OCREngineError) as exc:
        return JSONResponse(
            status_code=422,
            content={"status": "error", "detail": str(exc)},
        )
    except Exception:
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "detail": "Unexpected error while processing the uploaded document.",
            },
        )
    finally:
        await file.close()

    response_payload = _build_ocr_response_payload(uploaded, ocr_result)
    _persist_json(EXTRACTED_TEXT_DIR, uploaded.document_id, response_payload)
    return response_payload


@app.post("/api/documents/analyze")
async def analyze_uploaded_document(file: UploadFile = File(...)):
    """Phase 1 + Phase 2 endpoint: OCR -> Classification -> Regex Extraction -> Validation."""
    try:
        content = await file.read()
        uploaded = validate_and_store_upload(file.filename, content)
        ocr_result = await run_in_threadpool(
            run_ocr_on_document,
            uploaded.stored_path,
            file_kind=uploaded.file_kind,
        )
    except DocumentUploadError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"status": "error", "detail": exc.message},
        )
    except (PDFProcessingError, ImageProcessingError, OCREngineError) as exc:
        return JSONResponse(
            status_code=422,
            content={"status": "error", "detail": str(exc)},
        )
    except Exception:
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "detail": "Unexpected error while analyzing the uploaded document.",
            },
        )
    finally:
        await file.close()

    ocr_payload = _build_ocr_response_payload(uploaded, ocr_result)
    _persist_json(EXTRACTED_TEXT_DIR, uploaded.document_id, ocr_payload)

    classification = classify_document(
        ocr_result.raw_text,
        ocr_average_confidence=ocr_result.average_confidence,
    )
    extraction = extract_and_validate_document(
        document_type=classification.effective_type,
        raw_text=ocr_result.raw_text,
        ocr_result=ocr_result,
        document_id=uploaded.document_id,
    )

    structured_record = {
        "document_id": uploaded.document_id,
        "classification": classification.model_dump(),
        "extraction": extraction.model_dump(),
    }
    _persist_json(STRUCTURED_DATA_DIR, uploaded.document_id, structured_record)

    return {
        "status": "success",
        **ocr_payload,
        "classification": structured_record["classification"],
        "extraction": structured_record["extraction"],
    }


@app.post("/api/documents/reextract")
def reextract_with_manual_type(payload: ReextractRequest):
    """Re-run Regex extraction and validation after user corrects the document type."""
    try:
        ocr_payload = _load_saved_json(EXTRACTED_TEXT_DIR, payload.document_id)
    except DocumentUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    base_classification = classify_document(
        ocr_payload.get("raw_text", ""),
        ocr_average_confidence=ocr_payload.get("average_confidence"),
    )
    updated_classification = apply_manual_classification_override(
        base_classification,
        payload.document_type,
    )
    extraction = extract_and_validate_document(
        document_type=updated_classification.effective_type,
        raw_text=ocr_payload.get("raw_text", ""),
        ocr_result=ocr_payload,
        document_id=payload.document_id,
    )

    structured_record = {
        "document_id": payload.document_id,
        "classification": updated_classification.model_dump(),
        "extraction": extraction.model_dump(),
    }
    _persist_json(STRUCTURED_DATA_DIR, payload.document_id, structured_record)

    return {
        "status": "success",
        "document_id": payload.document_id,
        "classification": structured_record["classification"],
        "extraction": structured_record["extraction"],
    }


@app.post("/api/documents/validate")
def validate_manual_corrections(payload: ManualValidationRequest):
    """Re-validate user-edited extracted values and save structured JSON privately."""
    try:
        ocr_payload = _load_saved_json(EXTRACTED_TEXT_DIR, payload.document_id)
    except DocumentUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    previous_fields: dict[str, dict[str, Any]] = {}
    prev_record_path = STRUCTURED_DATA_DIR / f"{payload.document_id}.json"
    prev_classification: dict[str, Any] | None = None
    if prev_record_path.is_file():
        prev_record = json.loads(prev_record_path.read_text(encoding="utf-8"))
        prev_classification = prev_record.get("classification")
        previous_fields = (prev_record.get("extraction") or {}).get("fields") or {}

    extraction = revalidate_manual_edits(
        document_type=payload.document_type,
        edited_fields=payload.edited_fields,
        transactions=payload.transactions,
        previous_fields=previous_fields,
        ocr_average_confidence=ocr_payload.get("average_confidence"),
        document_id=payload.document_id,
    )

    if prev_classification is None:
        prev_classification = classify_document(
            ocr_payload.get("raw_text", ""),
            ocr_average_confidence=ocr_payload.get("average_confidence"),
        ).model_dump()

    structured_record = {
        "document_id": payload.document_id,
        "classification": prev_classification,
        "extraction": extraction.model_dump(),
    }
    _persist_json(STRUCTURED_DATA_DIR, payload.document_id, structured_record)

    return {
        "status": "success",
        "document_id": payload.document_id,
        "classification": prev_classification,
        "extraction": structured_record["extraction"],
    }


@app.get("/api/documents/preview/{document_id}")
def preview_uploaded_document(document_id: str):
    """Serve a privately stored document safely for inline preview without public static URLs."""
    try:
        stored_path, media_type = get_stored_document_path(document_id)
    except DocumentUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return FileResponse(
        path=stored_path,
        media_type=media_type,
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": "inline",
        },
    )


@app.get("/api/documents/preview/{document_id}/page/{page_number}")
def preview_document_page_image(document_id: str, page_number: int):
    """Serve an image preview for any page of an uploaded PDF or image document."""
    if page_number < 1:
        raise HTTPException(status_code=400, detail="Page number must be >= 1.")

    try:
        stored_path, media_type = get_stored_document_path(document_id)
    except DocumentUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    if media_type == "application/pdf":
        try:
            png_bytes = render_pdf_preview_png(stored_path, page_number=page_number)
        except PDFProcessingError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    return FileResponse(
        path=stored_path,
        media_type=media_type,
        headers={"Cache-Control": "no-store"},
    )


# =========================================
# SEQUENTIAL DOCUMENT WORKFLOW & PREFILL API
# =========================================


def _validate_step_key(step_key: str) -> StepKey:
    if step_key not in WORKFLOW_STEPS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported workflow step '{step_key}'. Expected one of {WORKFLOW_STEPS}.",
        )
    return step_key  # type: ignore[return-value]


def _merge_preserved_sensitive_fields(
    doc_type: DocumentType,
    edited_fields: dict[str, Any],
    previous_fields: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Preserve server-stored PAN/account values when the client submits unchanged masked placeholders."""
    merged = dict(edited_fields)
    if doc_type == "PAN Card":
        prev_pan = (previous_fields.get("pan_number") or {}).get("value")
        if "pan_number" not in merged:
            merged["pan_number"] = prev_pan
        elif isinstance(merged.get("pan_number"), str) and prev_pan:
            submitted = merged["pan_number"].strip().upper()
            if submitted == mask_pan_number(str(prev_pan)):
                merged["pan_number"] = prev_pan
    elif doc_type == "Bank Statement":
        prev_acc = (previous_fields.get("account_number_masked") or {}).get("value")
        if "account_number_masked" not in merged:
            merged["account_number_masked"] = prev_acc
        prev_period = (previous_fields.get("statement_period") or {}).get("value")
        start_val = merged.get("statement_start_date")
        end_val = merged.get("statement_end_date")
        if (
            start_val
            and end_val
            and (
                "statement_period" not in merged
                or merged.get("statement_period") in {None, "", prev_period}
            )
            and (
                start_val != (previous_fields.get("statement_start_date") or {}).get("value")
                or end_val != (previous_fields.get("statement_end_date") or {}).get("value")
            )
        ):
            merged["statement_period"] = f"{str(start_val).strip()} to {str(end_val).strip()}"
    if doc_type in {"Salary Slip", "Bank Statement"} and "currency" not in merged:
        merged["currency"] = "INR"
    return merged


def _apply_default_inr_currency(
    extraction: Any,
    ocr_average_confidence: float | None,
    document_id: str | None,
) -> Any:
    """Ensure Salary Slip and Bank Statement default currency to INR when hidden from UI."""
    if extraction.document_type not in {"Salary Slip", "Bank Statement"}:
        return extraction
    cur_field = extraction.fields.get("currency")
    if cur_field is not None and cur_field.value == "INR" and cur_field.validation_status == "Valid":
        return extraction

    fields_copy: dict[str, ExtractedField] = {}
    for k, f in extraction.fields.items():
        if k == "currency":
            fields_copy[k] = ExtractedField(
                value="INR",
                source_text=f.source_text,
                ocr_confidence=f.ocr_confidence,
                extraction_status="extracted",
                validation_status="Valid",
                validation_message=None,
            )
        else:
            fields_copy[k] = ExtractedField(
                value=f.value,
                source_text=f.source_text,
                ocr_confidence=f.ocr_confidence,
                extraction_status=f.extraction_status,
                validation_status="Valid" if f.value is not None else "Needs Review",
            )
    if "currency" not in fields_copy:
        fields_copy["currency"] = ExtractedField(
            value="INR",
            extraction_status="extracted",
            validation_status="Valid",
        )
    return validate_extraction(
        document_type=extraction.document_type,
        fields=fields_copy,
        transactions=list(extraction.transactions or []),
        conflicts=list(extraction.conflicts or []),
        ocr_average_confidence=ocr_average_confidence,
        document_id=document_id,
        manually_edited=bool(extraction.manually_edited),
    )


def _revalidate_stored_extraction_without_override(
    document_type: DocumentType,
    prev_extraction: dict[str, Any],
    ocr_payload: dict[str, Any],
    document_id: str,
):
    """Re-run validation on stored extraction payload while preserving manual-edit provenance."""
    raw_fields = prev_extraction.get("fields") or {}
    rebuilt_fields: dict[str, ExtractedField] = {}
    for key, meta in raw_fields.items():
        if not isinstance(meta, dict):
            continue
        rebuilt_fields[key] = ExtractedField(
            value=meta.get("value"),
            source_text=meta.get("source_text"),
            ocr_confidence=meta.get("ocr_confidence"),
            extraction_status=meta.get("extraction_status", "missing"),
            validation_status="Valid" if meta.get("value") is not None else "Needs Review",
        )
    rebuilt_txns = [
        BankTransaction.model_construct(**txn)
        for txn in (prev_extraction.get("transactions") or [])
        if isinstance(txn, dict)
    ]
    return validate_extraction(
        document_type=document_type,
        fields=rebuilt_fields,
        transactions=rebuilt_txns,
        conflicts=list(prev_extraction.get("conflicts") or []),
        ocr_average_confidence=ocr_payload.get("average_confidence"),
        document_id=document_id,
        manually_edited=bool(prev_extraction.get("manually_edited", False)),
    )


def _refresh_prefill_if_verified(session: WorkflowSession) -> None:
    if not all_documents_verified(session):
        return
    salary_data = session.steps["salary_slip"].structured_data or {}
    bank_data = session.steps["bank_statement"].structured_data or {}
    pan_data = session.steps["pan_card"].structured_data or {}
    session.application.prefilled = build_prefilled_application_data(
        salary_data=salary_data,
        bank_data=bank_data,
        pan_data=pan_data,
    )


@app.get("/api/workflow/state")
def get_workflow_state(request: Request):
    """Initialize or restore server-side sequential verification progress."""
    session, _ = _resolve_workflow_session(request)
    return _workflow_json_response(
        {"status": "success", "workflow": build_public_workflow_state(session)},
        session,
    )


@app.post("/api/workflow/reset")
def reset_workflow(request: Request):
    """Safely clear current session state and remove uploaded document artifacts."""
    raw_sid = request.cookies.get(SESSION_COOKIE_NAME) or request.headers.get("X-Workflow-Session")
    fresh = reset_session_and_cleanup(
        raw_sid,
        session_dir=SESSIONS_DIR,
        uploads_dir=UPLOADS_DIR,
        extracted_dir=EXTRACTED_TEXT_DIR,
        structured_dir=STRUCTURED_DATA_DIR,
    )
    return _workflow_json_response(
        {
            "status": "success",
            "message": "Workflow session reset and uploaded documents cleaned up.",
            "workflow": build_public_workflow_state(fresh),
        },
        fresh,
    )


@app.post("/api/workflow/step/{step_key}/upload")
async def upload_workflow_step_document(
    step_key: str,
    request: Request,
    file: UploadFile = File(...),
):
    """Run OCR -> Classification -> Regex Extraction -> Validation for an unlocked workflow step."""
    typed_step = _validate_step_key(step_key)
    session, _ = _resolve_workflow_session(request)

    if not is_step_unlocked(session, typed_step):
        return _workflow_json_response(
            {
                "status": "error",
                "detail": (
                    f"Step '{typed_step}' is locked until prior document steps are "
                    "validated and saved."
                ),
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=403,
        )

    try:
        content = await file.read()
        uploaded = validate_and_store_upload(file.filename, content, upload_dir=UPLOADS_DIR)
        ocr_result = await run_in_threadpool(
            run_ocr_on_document,
            uploaded.stored_path,
            file_kind=uploaded.file_kind,
        )
    except DocumentUploadError as exc:
        return _workflow_json_response(
            {"status": "error", "detail": exc.message, "workflow": build_public_workflow_state(session)},
            session,
            status_code=exc.status_code,
        )
    except (PDFProcessingError, ImageProcessingError, OCREngineError) as exc:
        return _workflow_json_response(
            {"status": "error", "detail": str(exc), "workflow": build_public_workflow_state(session)},
            session,
            status_code=422,
        )
    except Exception:
        return _workflow_json_response(
            {
                "status": "error",
                "detail": "Unexpected error while processing the uploaded document.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=500,
        )
    finally:
        await file.close()

    ocr_payload = _build_ocr_response_payload(uploaded, ocr_result)
    _persist_json(EXTRACTED_TEXT_DIR, uploaded.document_id, ocr_payload)

    expected_type = STEP_TO_DOC_TYPE[typed_step]
    classification = classify_document(
        ocr_result.raw_text,
        ocr_average_confidence=ocr_result.average_confidence,
    )
    extraction = extract_and_validate_document(
        document_type=classification.effective_type,
        raw_text=ocr_result.raw_text,
        ocr_result=ocr_result,
        document_id=uploaded.document_id,
    )
    extraction = _apply_default_inr_currency(
        extraction,
        ocr_average_confidence=ocr_result.average_confidence,
        document_id=uploaded.document_id,
    )
    readiness = evaluate_workflow_step_readiness(expected_type, classification, extraction)

    structured_record = {
        "document_id": uploaded.document_id,
        "classification": classification.model_dump(),
        "extraction": extraction.model_dump(),
    }
    _persist_json(STRUCTURED_DATA_DIR, uploaded.document_id, structured_record)

    invalidate_step_and_downstream(session, typed_step)
    rec = session.steps[typed_step]
    rec.document_id = uploaded.document_id
    if uploaded.document_id not in rec.linked_document_ids:
        rec.linked_document_ids.append(uploaded.document_id)
    rec.filename = uploaded.original_filename
    rec.file_kind = uploaded.file_kind
    rec.page_count = ocr_result.page_count
    rec.verified = False
    rec.verified_at = None
    rec.classification = structured_record["classification"]
    rec.structured_data = structured_record["extraction"]["structured_data"]
    rec.fields = structured_record["extraction"]["fields"]
    rec.transactions = structured_record["extraction"]["transactions"]
    rec.readiness = readiness

    save_session(session, session_dir=SESSIONS_DIR)
    return _workflow_json_response(
        {"status": "success", "workflow": build_public_workflow_state(session)},
        session,
    )


@app.post("/api/workflow/step/{step_key}/revalidate")
def revalidate_workflow_step(
    step_key: str,
    payload: WorkflowRevalidateRequest,
    request: Request,
):
    """Apply manual edits or classification correction and re-run backend validation."""
    typed_step = _validate_step_key(step_key)
    session, _ = _resolve_workflow_session(request)

    if not is_step_unlocked(session, typed_step):
        return _workflow_json_response(
            {
                "status": "error",
                "detail": f"Step '{typed_step}' is locked until prior steps are verified.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=403,
        )

    rec = session.steps[typed_step]
    if not rec.document_id:
        return _workflow_json_response(
            {
                "status": "error",
                "detail": "Please upload a document before revalidating fields.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=400,
        )

    try:
        ocr_payload = _load_saved_json(EXTRACTED_TEXT_DIR, rec.document_id)
        prev_record = _load_saved_json(STRUCTURED_DATA_DIR, rec.document_id)
    except DocumentUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    cls_obj = DocumentClassificationResult.model_validate(prev_record["classification"])
    prev_fields = (prev_record.get("extraction") or {}).get("fields") or {}
    expected_type = STEP_TO_DOC_TYPE[typed_step]

    if payload.document_type and payload.document_type != cls_obj.effective_type and not payload.edited_fields:
        cls_obj = apply_manual_classification_override(cls_obj, payload.document_type)
        extraction = extract_and_validate_document(
            document_type=cls_obj.effective_type,
            raw_text=ocr_payload.get("raw_text", ""),
            ocr_result=ocr_payload,
            document_id=rec.document_id,
        )
        extraction = _apply_default_inr_currency(
            extraction,
            ocr_average_confidence=ocr_payload.get("average_confidence"),
            document_id=rec.document_id,
        )
    else:
        if payload.document_type and payload.document_type != cls_obj.effective_type:
            cls_obj = apply_manual_classification_override(cls_obj, payload.document_type)
        target_type = cls_obj.effective_type
        merged_edits = _merge_preserved_sensitive_fields(
            target_type,
            payload.edited_fields,
            prev_fields,
        )
        txns = payload.transactions if payload.transactions is not None else rec.transactions
        extraction = revalidate_manual_edits(
            document_type=target_type,
            edited_fields=merged_edits,
            transactions=txns,
            previous_fields=prev_fields,
            ocr_average_confidence=ocr_payload.get("average_confidence"),
            document_id=rec.document_id,
        )

    readiness = evaluate_workflow_step_readiness(expected_type, cls_obj, extraction)
    structured_record = {
        "document_id": rec.document_id,
        "classification": cls_obj.model_dump(),
        "extraction": extraction.model_dump(),
    }
    _persist_json(STRUCTURED_DATA_DIR, rec.document_id, structured_record)

    rec.verified = False
    rec.verified_at = None
    session.application.submitted = False
    session.application.submitted_at = None
    session.application.submission_status = None
    session.application.prediction = None
    rec.classification = structured_record["classification"]
    rec.structured_data = structured_record["extraction"]["structured_data"]
    rec.fields = structured_record["extraction"]["fields"]
    rec.transactions = structured_record["extraction"]["transactions"]
    rec.readiness = readiness
    save_session(session, session_dir=SESSIONS_DIR)

    return _workflow_json_response(
        {"status": "success", "workflow": build_public_workflow_state(session)},
        session,
    )


@app.post("/api/workflow/step/{step_key}/save")
def save_verified_workflow_step(
    step_key: str,
    payload: WorkflowSaveRequest,
    request: Request,
):
    """Server-side verification gate: revalidate and save step only when all required fields pass."""
    typed_step = _validate_step_key(step_key)
    session, _ = _resolve_workflow_session(request)

    if not is_step_unlocked(session, typed_step):
        return _workflow_json_response(
            {
                "status": "error",
                "detail": f"Step '{typed_step}' is locked until prior steps are verified.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=403,
        )

    rec = session.steps[typed_step]
    if not rec.document_id:
        return _workflow_json_response(
            {
                "status": "error",
                "detail": "Upload and verify a document before saving this step.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=400,
        )

    try:
        ocr_payload = _load_saved_json(EXTRACTED_TEXT_DIR, rec.document_id)
        prev_record = _load_saved_json(STRUCTURED_DATA_DIR, rec.document_id)
    except DocumentUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    cls_obj = DocumentClassificationResult.model_validate(prev_record["classification"])
    prev_extraction = prev_record.get("extraction") or {}
    prev_fields = prev_extraction.get("fields") or {}
    expected_type = STEP_TO_DOC_TYPE[typed_step]

    if payload.edited_fields is not None:
        merged_edits = _merge_preserved_sensitive_fields(
            cls_obj.effective_type,
            payload.edited_fields,
            prev_fields,
        )
        txns = payload.transactions if payload.transactions is not None else rec.transactions
        extraction = revalidate_manual_edits(
            document_type=cls_obj.effective_type,
            edited_fields=merged_edits,
            transactions=txns,
            previous_fields=prev_fields,
            ocr_average_confidence=ocr_payload.get("average_confidence"),
            document_id=rec.document_id,
        )
    else:
        extraction = _revalidate_stored_extraction_without_override(
            document_type=cls_obj.effective_type,
            prev_extraction=prev_extraction,
            ocr_payload=ocr_payload,
            document_id=rec.document_id,
        )

    readiness = evaluate_workflow_step_readiness(expected_type, cls_obj, extraction)
    structured_record = {
        "document_id": rec.document_id,
        "classification": cls_obj.model_dump(),
        "extraction": extraction.model_dump(),
    }
    _persist_json(STRUCTURED_DATA_DIR, rec.document_id, structured_record)

    rec.classification = structured_record["classification"]
    rec.structured_data = structured_record["extraction"]["structured_data"]
    rec.fields = structured_record["extraction"]["fields"]
    rec.transactions = structured_record["extraction"]["transactions"]
    rec.readiness = readiness

    if not readiness["can_save"]:
        rec.verified = False
        rec.verified_at = None
        save_session(session, session_dir=SESSIONS_DIR)
        return _workflow_json_response(
            {
                "status": "error",
                "detail": readiness["overall_message"],
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=422,
        )

    rec.verified = True
    rec.verified_at = _iso_utc(_utc_now())

    try:
        _refresh_prefill_if_verified(session)
    except ValueError as exc:
        rec.verified = False
        rec.verified_at = None
        save_session(session, session_dir=SESSIONS_DIR)
        return _workflow_json_response(
            {
                "status": "error",
                "detail": str(exc),
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=422,
        )

    save_session(session, session_dir=SESSIONS_DIR)
    return _workflow_json_response(
        {
            "status": "success",
            "message": readiness["overall_message"],
            "workflow": build_public_workflow_state(session),
        },
        session,
    )


@app.get("/api/workflow/application/prefill")
def get_prefilled_loan_application(request: Request):
    """Return auto-populated loan application data strictly after all 3 documents are verified."""
    session, _ = _resolve_workflow_session(request)
    if not all_documents_verified(session):
        return _workflow_json_response(
            {
                "status": "error",
                "detail": (
                    "Loan application is locked until Salary Slip, Bank Statement, "
                    "and PAN Card are all verified and saved."
                ),
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=403,
        )

    _refresh_prefill_if_verified(session)
    save_session(session, session_dir=SESSIONS_DIR)
    return _workflow_json_response(
        {
            "status": "success",
            "prefilled": session.application.prefilled,
            "workflow": build_public_workflow_state(session),
        },
        session,
    )


@app.post("/api/workflow/application/revalidate-prefill")
def revalidate_prefilled_fields(
    payload: PrefillCorrectionRequest,
    request: Request,
):
    """Allow controlled edits to prefilled document-derived fields and keep sources consistent."""
    session, _ = _resolve_workflow_session(request)
    if not all_documents_verified(session):
        return _workflow_json_response(
            {
                "status": "error",
                "detail": "Loan application is locked until all three documents are verified.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=403,
        )

    edited_names: list[str] = []
    pan_rec = session.steps["pan_card"]
    sal_rec = session.steps["salary_slip"]
    if not pan_rec.document_id or not sal_rec.document_id:
        raise HTTPException(status_code=400, detail="Verified document records missing.")

    try:
        pan_ocr = _load_saved_json(EXTRACTED_TEXT_DIR, pan_rec.document_id)
        pan_prev = _load_saved_json(STRUCTURED_DATA_DIR, pan_rec.document_id)
        sal_ocr = _load_saved_json(EXTRACTED_TEXT_DIR, sal_rec.document_id)
        sal_prev = _load_saved_json(STRUCTURED_DATA_DIR, sal_rec.document_id)
    except DocumentUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    pan_cls = DocumentClassificationResult.model_validate(pan_prev["classification"])
    pan_prev_fields = (pan_prev.get("extraction") or {}).get("fields") or {}
    pan_edits = {k: v.get("value") for k, v in pan_prev_fields.items() if isinstance(v, dict)}
    if payload.applicant_name is not None:
        pan_edits["name"] = payload.applicant_name
        edited_names.append("applicant_name")
    if payload.date_of_birth is not None:
        pan_edits["date_of_birth"] = payload.date_of_birth
        edited_names.append("date_of_birth")

    pan_ext = revalidate_manual_edits(
        document_type="PAN Card",
        edited_fields=pan_edits,
        transactions=[],
        previous_fields=pan_prev_fields,
        ocr_average_confidence=pan_ocr.get("average_confidence"),
        document_id=pan_rec.document_id,
    )
    pan_ready = evaluate_workflow_step_readiness("PAN Card", pan_cls, pan_ext)

    sal_cls = DocumentClassificationResult.model_validate(sal_prev["classification"])
    sal_prev_fields = (sal_prev.get("extraction") or {}).get("fields") or {}
    sal_edits = {k: v.get("value") for k, v in sal_prev_fields.items() if isinstance(v, dict)}
    if payload.net_salary is not None:
        sal_edits["net_salary"] = payload.net_salary
        edited_names.append("net_salary")
    if payload.gross_salary is not None:
        sal_edits["gross_salary"] = payload.gross_salary
        edited_names.append("gross_salary")
    if payload.deductions is not None:
        sal_edits["deductions"] = payload.deductions
        edited_names.append("deductions")
    if payload.payment_frequency is not None:
        sal_edits["payment_frequency"] = payload.payment_frequency
        edited_names.append("payment_frequency")
    if payload.employer_name is not None:
        sal_edits["employer_name"] = payload.employer_name
        edited_names.append("employer_name")

    sal_ext = revalidate_manual_edits(
        document_type="Salary Slip",
        edited_fields=sal_edits,
        transactions=[],
        previous_fields=sal_prev_fields,
        ocr_average_confidence=sal_ocr.get("average_confidence"),
        document_id=sal_rec.document_id,
    )
    sal_ready = evaluate_workflow_step_readiness("Salary Slip", sal_cls, sal_ext)

    if not pan_ready["can_save"] or not sal_ready["can_save"]:
        errors = []
        if not pan_ready["can_save"]:
            errors.append(pan_ready["overall_message"])
        if not sal_ready["can_save"]:
            errors.append(sal_ready["overall_message"])
        return _workflow_json_response(
            {
                "status": "error",
                "detail": " | ".join(errors),
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=422,
        )

    try:
        new_prefill = build_prefilled_application_data(
            salary_data=sal_ext.structured_data.model_dump(),
            bank_data=session.steps["bank_statement"].structured_data or {},
            pan_data=pan_ext.structured_data.model_dump(),
        )
    except ValueError as exc:
        return _workflow_json_response(
            {"status": "error", "detail": str(exc), "workflow": build_public_workflow_state(session)},
            session,
            status_code=422,
        )

    # Commit consistent updates to both structured records and session state.
    _persist_json(
        STRUCTURED_DATA_DIR,
        pan_rec.document_id,
        {
            "document_id": pan_rec.document_id,
            "classification": pan_cls.model_dump(),
            "extraction": pan_ext.model_dump(),
        },
    )
    _persist_json(
        STRUCTURED_DATA_DIR,
        sal_rec.document_id,
        {
            "document_id": sal_rec.document_id,
            "classification": sal_cls.model_dump(),
            "extraction": sal_ext.model_dump(),
        },
    )

    pan_rec.structured_data = pan_ext.structured_data.model_dump()
    pan_rec.fields = {k: v.model_dump() for k, v in pan_ext.fields.items()}
    pan_rec.readiness = pan_ready

    sal_rec.structured_data = sal_ext.structured_data.model_dump()
    sal_rec.fields = {k: v.model_dump() for k, v in sal_ext.fields.items()}
    sal_rec.readiness = sal_ready

    session.application.prefilled = new_prefill
    session.application.prefill_edited_fields = list(
        dict.fromkeys(session.application.prefill_edited_fields + edited_names)
    )
    if session.application.user_inputs.get("loan_amnt"):
        loan_amnt = float(session.application.user_inputs["loan_amnt"])
        emp_len = float(session.application.user_inputs.get("person_emp_length", 0.0))
        cred_hist = int(session.application.user_inputs.get("cb_person_cred_hist_length", 0))
        grade_result = evaluate_risk_grade(
            loan_amnt=loan_amnt,
            annual_income=new_prefill["annual_income"],
            closing_balance=new_prefill["closing_balance"],
            person_emp_length=emp_len,
            cb_person_cred_hist_length=cred_hist,
        )
        session.application.computed_metrics.update(
            {
                "loan_to_income_ratio": grade_result.loan_to_income_ratio,
                "balance_coverage_ratio": grade_result.balance_coverage_ratio,
                "currency": new_prefill["currency"],
                "risk_grading_enabled": True,
                "risk_score": grade_result.risk_score,
                "max_score": grade_result.max_score,
                "loan_grade": grade_result.loan_grade,
                "risk_tier": grade_result.risk_tier,
                "assigned_interest_rate": grade_result.assigned_interest_rate,
                "risk_methodology": grade_result.methodology,
                "risk_disclaimer": grade_result.disclaimer,
                "risk_breakdown": [item.model_dump() for item in grade_result.breakdown],
            }
        )
    session.application.submitted = False
    session.application.submitted_at = None
    session.application.submission_status = None
    session.application.prediction = None

    save_session(session, session_dir=SESSIONS_DIR)
    return _workflow_json_response(
        {
            "status": "success",
            "message": "Prefilled verified details revalidated and updated consistently.",
            "workflow": build_public_workflow_state(session),
        },
        session,
    )


@app.post("/api/workflow/application/grade")
def calculate_application_risk_grade(
    payload: WorkflowGradePreviewRequest,
    request: Request,
):
    """Compute backend project-defined risk score, read-only grade, and post-grade interest rate."""
    session, _ = _resolve_workflow_session(request)
    if not all_documents_verified(session):
        return _workflow_json_response(
            {
                "status": "error",
                "detail": "Risk grading requires all three documents to be verified first.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=403,
        )

    if payload.loan_amnt <= 0 or payload.loan_amnt > 1_000_000_000:
        return _workflow_json_response(
            {
                "status": "error",
                "detail": "Requested loan amount must be greater than zero.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=422,
        )
    if payload.person_emp_length < 0 or payload.person_emp_length > 60:
        return _workflow_json_response(
            {
                "status": "error",
                "detail": "Employment length must be between 0 and 60 years.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=422,
        )
    if payload.cb_person_cred_hist_length < 0 or payload.cb_person_cred_hist_length > 60:
        return _workflow_json_response(
            {
                "status": "error",
                "detail": "Credit history length must be between 0 and 60 years.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=422,
        )

    try:
        _refresh_prefill_if_verified(session)
        prefilled = session.application.prefilled
        grade_result = evaluate_risk_grade(
            loan_amnt=payload.loan_amnt,
            annual_income=prefilled["annual_income"],
            closing_balance=prefilled["closing_balance"],
            person_emp_length=payload.person_emp_length,
            cb_person_cred_hist_length=payload.cb_person_cred_hist_length,
        )
    except ValueError as exc:
        return _workflow_json_response(
            {"status": "error", "detail": str(exc), "workflow": build_public_workflow_state(session)},
            session,
            status_code=422,
        )

    return _workflow_json_response(
        {
            "status": "success",
            "risk_assessment": grade_result.model_dump(),
        },
        session,
    )


def _validate_application_submit_payload(
    payload: WorkflowApplicationSubmitRequest,
    session: WorkflowSession,
) -> tuple[tuple[str, str] | None, JSONResponse | None]:
    """Validate and normalize loan application inputs shared by /submit and /predict."""
    home_norm = payload.person_home_ownership.strip().upper()
    intent_norm = payload.loan_intent.strip().upper()
    if home_norm not in SUPPORTED_HOME_OWNERSHIP:
        return None, _workflow_json_response(
            {
                "status": "error",
                "detail": f"Unsupported home ownership '{payload.person_home_ownership}'. Allowed: {SUPPORTED_HOME_OWNERSHIP}",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=422,
        )
    if intent_norm not in SUPPORTED_LOAN_INTENTS:
        return None, _workflow_json_response(
            {
                "status": "error",
                "detail": f"Unsupported loan intent '{payload.loan_intent}'. Allowed: {SUPPORTED_LOAN_INTENTS}",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=422,
        )
    if payload.loan_amnt <= 0 or payload.loan_amnt > 1_000_000_000:
        return None, _workflow_json_response(
            {
                "status": "error",
                "detail": "Requested loan amount must be greater than zero.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=422,
        )
    if payload.person_emp_length < 0 or payload.person_emp_length > 60:
        return None, _workflow_json_response(
            {
                "status": "error",
                "detail": "Employment length must be between 0 and 60 years.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=422,
        )
    if payload.cb_person_cred_hist_length < 0 or payload.cb_person_cred_hist_length > 60:
        return None, _workflow_json_response(
            {
                "status": "error",
                "detail": "Credit history length must be between 0 and 60 years.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=422,
        )
    return (home_norm, intent_norm), None


@app.post("/api/workflow/application/submit")
def submit_verified_loan_application(
    payload: WorkflowApplicationSubmitRequest,
    request: Request,
):
    """Persist verified INR application with backend risk grading and enable ML prediction."""
    session, _ = _resolve_workflow_session(request)
    if not all_documents_verified(session):
        return _workflow_json_response(
            {
                "status": "error",
                "detail": (
                    "Loan application submission blocked: Salary Slip, Bank Statement, "
                    "and PAN Card must all be verified first."
                ),
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=403,
        )

    normalized, err_resp = _validate_application_submit_payload(payload, session)
    if err_resp is not None:
        return err_resp
    assert normalized is not None
    home_norm, intent_norm = normalized

    try:
        _refresh_prefill_if_verified(session)
        prefilled = session.application.prefilled
        lti_ratio = compute_loan_to_income_ratio(payload.loan_amnt, prefilled["annual_income"])
        bal_cov = compute_balance_coverage_ratio(prefilled["closing_balance"], payload.loan_amnt)
        grade_result = evaluate_risk_grade(
            loan_amnt=payload.loan_amnt,
            annual_income=prefilled["annual_income"],
            closing_balance=prefilled["closing_balance"],
            person_emp_length=payload.person_emp_length,
            cb_person_cred_hist_length=payload.cb_person_cred_hist_length,
        )
    except ValueError as exc:
        return _workflow_json_response(
            {"status": "error", "detail": str(exc), "workflow": build_public_workflow_state(session)},
            session,
            status_code=422,
        )

    session.application.user_inputs = {
        "person_home_ownership": home_norm,
        "loan_amnt": round(float(payload.loan_amnt), 2),
        "loan_intent": intent_norm,
        "person_emp_length": round(float(payload.person_emp_length), 1),
        "cb_person_cred_hist_length": int(payload.cb_person_cred_hist_length),
    }
    session.application.computed_metrics = {
        "loan_to_income_ratio": lti_ratio,
        "balance_coverage_ratio": bal_cov,
        "currency": prefilled["currency"],
        "risk_grading_enabled": True,
        "risk_score": grade_result.risk_score,
        "max_score": grade_result.max_score,
        "loan_grade": grade_result.loan_grade,
        "risk_tier": grade_result.risk_tier,
        "assigned_interest_rate": grade_result.assigned_interest_rate,
        "risk_methodology": grade_result.methodology,
        "risk_disclaimer": grade_result.disclaimer,
        "risk_breakdown": [item.model_dump() for item in grade_result.breakdown],
        "prediction_enabled": True,
        "prediction_status": "Ready for automated loan prediction.",
    }
    session.application.submitted = True
    session.application.submitted_at = _iso_utc(_utc_now())
    session.application.submission_status = "verified_and_graded"
    session.application.prediction = None

    save_session(session, session_dir=SESSIONS_DIR)
    return _workflow_json_response(
        {
            "status": "success",
            "message": (
                f"Application verified, risk-graded ({grade_result.loan_grade} at "
                f"{grade_result.assigned_interest_rate}%), and saved in {prefilled['currency']}. "
                "Click 'Predict Loan' to generate the loan approval decision and explanation."
            ),
            "risk_assessment": grade_result.model_dump(),
            "workflow": build_public_workflow_state(session),
        },
        session,
    )


@app.post("/api/workflow/application/predict")
def predict_verified_workflow_loan(
    request: Request,
    payload: WorkflowApplicationSubmitRequest | None = Body(default=None),
):
    """Calculate full INR model inputs from verified application & predict Approved/Rejected with reason."""
    session, _ = _resolve_workflow_session(request)
    if not all_documents_verified(session):
        return _workflow_json_response(
            {
                "status": "error",
                "detail": (
                    "Loan prediction blocked: Salary Slip, Bank Statement, "
                    "and PAN Card must all be verified first."
                ),
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=403,
        )

    if payload is not None:
        normalized, err_resp = _validate_application_submit_payload(payload, session)
        if err_resp is not None:
            return err_resp
        assert normalized is not None
        home_norm, intent_norm = normalized
        session.application.user_inputs = {
            "person_home_ownership": home_norm,
            "loan_amnt": round(float(payload.loan_amnt), 2),
            "loan_intent": intent_norm,
            "person_emp_length": round(float(payload.person_emp_length), 1),
            "cb_person_cred_hist_length": int(payload.cb_person_cred_hist_length),
        }
        session.application.submitted = True
        session.application.submitted_at = _iso_utc(_utc_now())
    elif not session.application.submitted or not session.application.user_inputs:
        return _workflow_json_response(
            {
                "status": "error",
                "detail": "Complete and save the Loan Application step before running Predict Loan.",
                "workflow": build_public_workflow_state(session),
            },
            session,
            status_code=400,
        )

    try:
        _refresh_prefill_if_verified(session)
        prefilled = session.application.prefilled
        ui = session.application.user_inputs
        loan_amnt = float(ui["loan_amnt"])
        emp_len = float(ui["person_emp_length"])
        cred_hist = int(ui["cb_person_cred_hist_length"])
        grade_result = evaluate_risk_grade(
            loan_amnt=loan_amnt,
            annual_income=prefilled["annual_income"],
            closing_balance=prefilled["closing_balance"],
            person_emp_length=emp_len,
            cb_person_cred_hist_length=cred_hist,
        )
    except ValueError as exc:
        return _workflow_json_response(
            {"status": "error", "detail": str(exc), "workflow": build_public_workflow_state(session)},
            session,
            status_code=422,
        )

    currency = str(prefilled.get("currency") or "INR")
    model_inputs = {
        "id": 11111,
        "person_age": int(prefilled["age"]),
        "person_income": float(prefilled["annual_income"]),
        "person_home_ownership": str(ui["person_home_ownership"]),
        "person_emp_length": emp_len,
        "loan_intent": str(ui["loan_intent"]),
        "loan_grade": grade_result.loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": grade_result.assigned_interest_rate,
        "loan_percent_income": grade_result.loan_to_income_ratio,
        "cb_person_cred_hist_length": cred_hist,
    }

    try:
        prediction_result = predict_loan_with_reason(
            model_inputs,
            loan_artifacts,
            closing_balance=prefilled.get("closing_balance"),
            balance_coverage_ratio=grade_result.balance_coverage_ratio,
            risk_score=grade_result.risk_score,
            risk_tier=grade_result.risk_tier,
            currency=currency,
        )
    except ValueError as exc:
        return _workflow_json_response(
            {"status": "error", "detail": str(exc), "workflow": build_public_workflow_state(session)},
            session,
            status_code=422,
        )

    prediction_record = {
        **prediction_result,
        "predicted_at": _iso_utc(_utc_now()),
    }
    session.application.computed_metrics.update(
        {
            "loan_to_income_ratio": grade_result.loan_to_income_ratio,
            "balance_coverage_ratio": grade_result.balance_coverage_ratio,
            "currency": currency,
            "risk_grading_enabled": True,
            "risk_score": grade_result.risk_score,
            "max_score": grade_result.max_score,
            "loan_grade": grade_result.loan_grade,
            "risk_tier": grade_result.risk_tier,
            "assigned_interest_rate": grade_result.assigned_interest_rate,
            "risk_methodology": grade_result.methodology,
            "risk_disclaimer": grade_result.disclaimer,
            "risk_breakdown": [item.model_dump() for item in grade_result.breakdown],
            "prediction_enabled": True,
            "prediction_status": prediction_record["reason"],
        }
    )
    session.application.prediction = prediction_record
    session.application.submission_status = "verified_graded_and_predicted"

    save_session(session, session_dir=SESSIONS_DIR)
    return _workflow_json_response(
        {
            "status": "success",
            "message": f"Predicted Result: {prediction_record['decision']}",
            "prediction": prediction_record,
            "workflow": build_public_workflow_state(session),
        },
        session,
    )
