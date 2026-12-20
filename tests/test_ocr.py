"""Phase 0 & Phase 1 automated tests: prediction preservation, upload, PDF/image processing, and EasyOCR."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app
from data.sample_documents.generate_samples import generate_all_samples
from modules.document_processing import (
    DocumentUploadError,
    ImageProcessingError,
    PDFProcessingError,
    detect_file_type,
    get_stored_document_path,
    load_image,
    preprocess_image_for_ocr,
    render_pdf_to_images,
    run_ocr_on_document,
    validate_and_store_upload,
)
from modules.loan_prediction import load_artifacts, predict_loan_application

client = TestClient(app)


@pytest.fixture(scope="module")
def sample_docs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Generate synthetic fictional documents for Phase 1 tests."""
    sample_dir = PROJECT_ROOT / "data" / "sample_documents"
    return generate_all_samples(sample_dir)


# =========================================================
# PHASE 0: EXISTING LOAN PREDICTION PRESERVATION TESTS
# =========================================================


def test_existing_artifacts_and_prediction_preserved():
    artifacts = load_artifacts()
    assert list(artifacts.home_encoder.classes_) == ["MORTGAGE", "OTHER", "OWN", "RENT"]
    assert list(artifacts.intent_encoder.classes_) == [
        "DEBTCONSOLIDATION",
        "EDUCATION",
        "HOMEIMPROVEMENT",
        "MEDICAL",
        "PERSONAL",
        "VENTURE",
    ]
    assert list(artifacts.grade_encoder.classes_) == ["A", "B", "C", "D", "E", "F", "G"]

    low_risk_payload = {
        "id": 11111,
        "person_age": 30,
        "person_income": 65000,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 6.0,
        "loan_intent": "PERSONAL",
        "loan_grade": "A",
        "loan_amnt": 8000,
        "loan_int_rate": 7.49,
        "loan_percent_income": 0.12,
        "cb_person_cred_hist_length": 5,
    }
    res_low = predict_loan_application(low_risk_payload, artifacts)
    assert res_low["raw_class"] == 0
    assert res_low["prediction"] == "Loan Approved"
    assert res_low["approval_probability"] > 0.5
    assert 0.0 <= res_low["default_probability"] <= 1.0

    high_risk_payload = {
        "id": 11111,
        "person_age": 24,
        "person_income": 35000,
        "person_home_ownership": "RENT",
        "person_emp_length": 1.0,
        "loan_intent": "MEDICAL",
        "loan_grade": "D",
        "loan_amnt": 13300,
        "loan_int_rate": 15.5,
        "loan_percent_income": 0.38,
        "cb_person_cred_hist_length": 3,
    }
    res_high = predict_loan_application(high_risk_payload, artifacts)
    assert res_high["raw_class"] == 1
    assert res_high["prediction"] == "Loan Rejected"
    assert res_high["default_probability"] > 0.5


def test_predict_api_and_form_preserve_existing_behavior():
    valid_payload = {
        "id": 11111,
        "person_age": 30,
        "person_income": 65000,
        "person_home_ownership": "MORTGAGE",
        "person_emp_length": 6.0,
        "loan_intent": "PERSONAL",
        "loan_grade": "A",
        "loan_amnt": 8000,
        "loan_int_rate": 7.49,
        "loan_percent_income": 0.12,
        "cb_person_cred_hist_length": 5,
    }

    # Production default: direct unverified calls to /predict and /predict_form are blocked (403).
    blocked_api = client.post("/predict", json=valid_payload)
    assert blocked_api.status_code == 403

    form_payload = {k: str(v) for k, v in valid_payload.items() if k != "id"}
    blocked_form = client.post("/predict_form", data=form_payload)
    assert blocked_form.status_code == 403

    # Isolated test-only override enables legacy USD-scale inference formatting checks.
    app.state.allow_legacy_usd_predict_for_test = True
    try:
        resp = client.post("/predict", json=valid_payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["prediction"] == "Loan Approved"
        assert "approval_probability" in body and "default_probability" in body

        form_resp = client.post("/predict_form", data=form_payload)
        assert form_resp.status_code == 200
        assert body["prediction"] in form_resp.text

        invalid_payload = dict(valid_payload, person_home_ownership="INVALID_TYPE")
        err_resp = client.post("/predict", json=invalid_payload)
        assert err_resp.status_code == 422
        assert "Unsupported value" in err_resp.json()["detail"]
    finally:
        app.state.allow_legacy_usd_predict_for_test = False


def test_home_page_has_sequential_workflow_and_removes_clutter():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Step 1 of 3 — Upload Salary Slip" in resp.text
    assert "Loan Application" in resp.text
    assert 'id="loanApplicationForm"' in resp.text
    assert 'id="predictLoanBtn"' in resp.text
    assert "color-scheme: dark;" in resp.text
    assert ".select-dark option" in resp.text
    assert "Predict Loan" in resp.text
    assert "Predicted Result:" in resp.text
    assert "Loan Application Form" in resp.text
    assert "Step 4" not in resp.text
    assert "Prefilled from Verified Documents" not in resp.text
    assert "Edit &amp; Revalidate Prefilled Info" not in resp.text
    assert 'value="DEBTCONSOLIDATION"' not in resp.text
    assert 'value="HOMEIMPROVEMENT"' not in resp.text
    assert "Project-Defined Risk Assessment" not in resp.text
    assert 'id="riskDisclaimerNote"' not in resp.text
    assert 'id="balCovDisplay"' not in resp.text
    assert 'id="submissionSummaryText"' not in resp.text
    assert 'id="predictReadyNote"' not in resp.text
    assert 'id="predictionCurrencyPill"' not in resp.text
    assert 'id="predictionReasonText"' not in resp.text
    assert "Original Raw Extracted Text (EasyOCR)" not in resp.text
    assert "Validation Summary" not in resp.text
    assert "Parsed Transactions" not in resp.text
    assert 'name="loan_grade"' not in resp.text
    assert "Disabled (Scale Compatibility Guard)" not in resp.text
    assert "Automated ML Loan Prediction" not in resp.text
    assert "no documented currency unit" not in resp.text


# =========================================================
# PHASE 1: UPLOAD VALIDATION & PRIVATE STORAGE TESTS
# =========================================================


def test_upload_rejects_unsupported_empty_oversized_and_corrupted(tmp_path: Path):
    # Unsupported extension
    with pytest.raises(DocumentUploadError) as exc_ext:
        validate_and_store_upload("script.txt", b"hello", upload_dir=tmp_path)
    assert exc_ext.value.status_code == 415

    # Empty file
    with pytest.raises(DocumentUploadError) as exc_empty:
        validate_and_store_upload("empty.pdf", b"", upload_dir=tmp_path)
    assert exc_empty.value.status_code == 400

    # Oversized file
    with pytest.raises(DocumentUploadError) as exc_big:
        validate_and_store_upload(
            "huge.pdf",
            b"%PDF-1.4" + b"0" * 1024,
            upload_dir=tmp_path,
            max_size_bytes=512,
        )
    assert exc_big.value.status_code == 413

    # Spoofed extension (PNG magic bytes inside .pdf)
    with pytest.raises(DocumentUploadError) as exc_spoof:
        validate_and_store_upload(
            "fake.pdf",
            b"\x89PNG\r\n\x1a\nfake",
            upload_dir=tmp_path,
        )
    assert exc_spoof.value.status_code == 415

    # Corrupted PDF bytes
    with pytest.raises(DocumentUploadError) as exc_bad_pdf:
        validate_and_store_upload(
            "broken.pdf",
            b"%PDF-1.4\ncorrupted-garbage-bytes",
            upload_dir=tmp_path,
        )
    assert exc_bad_pdf.value.status_code == 422

    # Corrupted PNG bytes
    with pytest.raises(DocumentUploadError) as exc_bad_png:
        validate_and_store_upload(
            "broken.png",
            b"\x89PNG\r\n\x1a\nbad-image-stream",
            upload_dir=tmp_path,
        )
    assert exc_bad_png.value.status_code == 422


def test_upload_private_storage_and_traversal_protection(
    sample_docs: dict[str, Path], tmp_path: Path
):
    pdf_bytes = sample_docs["salary_slip_pdf"].read_bytes()
    stored = validate_and_store_upload(
        "../../secret_salary_slip.pdf",
        pdf_bytes,
        upload_dir=tmp_path,
    )
    assert stored.stored_path.parent == tmp_path
    assert "static" not in str(stored.stored_path).lower()
    assert stored.original_filename == "secret_salary_slip.pdf"

    found_path, media_type = get_stored_document_path(stored.document_id, upload_dir=tmp_path)
    assert found_path == stored.stored_path
    assert media_type == "application/pdf"

    with pytest.raises(DocumentUploadError):
        get_stored_document_path("../app.py", upload_dir=tmp_path)


# =========================================================
# PHASE 1: PDF & IMAGE PREPROCESSING TESTS
# =========================================================


def test_pdf_and_image_processing(sample_docs: dict[str, Path], tmp_path: Path):
    assert detect_file_type(sample_docs["salary_slip_pdf"]) == "pdf"
    assert detect_file_type(sample_docs["pan_card_png"]) == "image"
    assert detect_file_type(sample_docs["salary_slip_jpg"]) == "image"

    # Multi-page PDF conversion
    pages, warnings = render_pdf_to_images(sample_docs["bank_statement_pdf"])
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert pages[1].page_number == 2
    assert pages[0].width > 0 and pages[0].height > 0
    assert warnings == []

    # Corrupted PDF error
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\nbroken")
    with pytest.raises(PDFProcessingError):
        render_pdf_to_images(bad_pdf)

    # Image preprocessing: small image upscaling + grayscale
    small_img = Image.new("RGB", (300, 180), color=(240, 240, 240))
    pre = preprocess_image_for_ocr(small_img, page_number=1, apply_threshold=True)
    assert pre.image_array.ndim == 2
    assert pre.processed_size[0] >= pre.original_size[0]
    assert pre.quality_metrics["was_upscaled"] is True
    assert pre.quality_metrics["was_downscaled"] is False
    assert pre.quality_metrics["threshold_applied"] is True
    assert pre.quality_metrics["low_quality_warning"] is True

    # Image preprocessing: oversized phone/scanner image downscaling
    large_img = Image.new("RGB", (3200, 2400), color=(245, 245, 245))
    pre_large = preprocess_image_for_ocr(large_img, page_number=1)
    assert max(pre_large.processed_size) == 2000
    assert pre_large.quality_metrics["original_width"] == 3200
    assert pre_large.quality_metrics["original_height"] == 2400
    assert pre_large.quality_metrics["was_downscaled"] is True

    # Corrupted image loading error
    bad_img = tmp_path / "corrupt.jpg"
    bad_img.write_bytes(b"\xff\xd8\xffbroken")
    with pytest.raises(ImageProcessingError):
        load_image(bad_img)


# =========================================================
# PHASE 1: EASYOCR ENGINE & END-TO-END ROUTE TESTS
# =========================================================


def test_easyocr_extracts_text_and_confidence_on_synthetic_docs(sample_docs: dict[str, Path]):
    # 1. Salary Slip PDF
    salary_res = run_ocr_on_document(sample_docs["salary_slip_pdf"])
    assert salary_res.page_count == 1
    assert salary_res.total_detections > 0
    assert salary_res.average_confidence > 0.60
    assert "Rahul Sharma" in salary_res.raw_text
    assert "45000" in salary_res.raw_text
    assert len(salary_res.pages[0].detections[0].bbox) == 4

    # 2. Multi-page Bank Statement PDF
    bank_res = run_ocr_on_document(sample_docs["bank_statement_pdf"])
    assert bank_res.page_count == 2
    assert "--- Page 1 ---" in bank_res.raw_text
    assert "--- Page 2 ---" in bank_res.raw_text
    assert "HORIZON FINBANK" in bank_res.raw_text.upper()
    assert "126000" in bank_res.raw_text

    # 3. PAN Card PNG
    pan_res = run_ocr_on_document(sample_docs["pan_card_png"])
    assert pan_res.page_count == 1
    assert pan_res.average_confidence > 0.60
    assert "ABCDE1234F" in pan_res.raw_text.upper()
    assert "RAHUL SHARMA" in pan_res.raw_text.upper()

    # 4. Salary Slip JPG
    jpg_res = run_ocr_on_document(sample_docs["salary_slip_jpg"])
    assert jpg_res.page_count == 1
    assert jpg_res.average_confidence > 0.60
    assert "Priya Verma" in jpg_res.raw_text
    assert "46000" in jpg_res.raw_text


def test_blank_image_handled_without_crashing(tmp_path: Path):
    blank_path = tmp_path / "blank.png"
    Image.new("RGB", (800, 600), color=(255, 255, 255)).save(blank_path)
    res = run_ocr_on_document(blank_path)
    assert res.total_detections == 0
    assert res.low_confidence_warning is True
    assert len(res.warnings) > 0


def test_fastapi_document_ocr_and_preview_endpoints(sample_docs: dict[str, Path]):
    # Valid multi-page PDF via API
    doc_id = None
    try:
        with sample_docs["bank_statement_pdf"].open("rb") as fh:
            resp = client.post(
                "/api/documents/ocr",
                files={"file": ("statement.pdf", fh, "application/pdf")},
            )
        assert resp.status_code == 200
        data = resp.json()
        doc_id = data["document_id"]
        assert data["status"] == "success"
        assert data["page_count"] == 2
        assert data["average_confidence_percent"] > 60.0
        assert "126000" in data["raw_text"]

        # Page 1 & Page 2 preview routes
        p1 = client.get(f"/api/documents/preview/{doc_id}/page/1")
        p2 = client.get(f"/api/documents/preview/{doc_id}/page/2")
        assert p1.status_code == 200 and p1.headers["content-type"] == "image/png"
        assert p2.status_code == 200 and p2.headers["content-type"] == "image/png"
    finally:
        if doc_id:
            for candidate in (
                PROJECT_ROOT / "outputs" / "uploads" / f"{doc_id}.pdf",
                PROJECT_ROOT / "outputs" / "extracted_text" / f"{doc_id}.json",
            ):
                if candidate.exists():
                    candidate.unlink()

    # Unsupported file via API
    bad_resp = client.post(
        "/api/documents/ocr",
        files={"file": ("notes.txt", b"plain text", "text/plain")},
    )
    assert bad_resp.status_code == 415
    assert bad_resp.json()["status"] == "error"

    # Corrupted PDF via API
    corrupt_resp = client.post(
        "/api/documents/ocr",
        files={"file": ("corrupt.pdf", b"%PDF-1.4\ngarbage", "application/pdf")},
    )
    assert corrupt_resp.status_code == 422
    assert corrupt_resp.json()["status"] == "error"
