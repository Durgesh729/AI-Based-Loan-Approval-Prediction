"""Phase 2.4 & 2.6 tests for document-level validation and human correction re-validation."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app
from data.sample_documents.generate_samples import generate_all_samples
from modules.document_processing import (
    OCRDetection,
    OCRDocumentResult,
    OCRPageResult,
    extract_and_validate_document,
    revalidate_manual_edits,
)

client = TestClient(app)


@pytest.fixture(scope="module")
def sample_docs() -> dict[str, Path]:
    return generate_all_samples(PROJECT_ROOT / "data" / "sample_documents")


def _cleanup_doc_artifacts(document_id: str | None) -> None:
    if not document_id:
        return
    for folder in ("uploads", "extracted_text", "structured_data"):
        target_dir = PROJECT_ROOT / "outputs" / folder
        if target_dir.is_dir():
            for file_path in target_dir.glob(f"{document_id}.*"):
                file_path.unlink()


def test_validation_detects_missing_required_vs_optional_fields():
    # Optional fields missing (employee_id, basic_salary, gross_salary, deductions),
    # all required fields present -> overall Valid when confidence is good.
    res_req_ok = extract_and_validate_document(
        document_type="Salary Slip",
        raw_text=(
            "Employer: Nova Systems Pvt Ltd\n"
            "Employee Name: Ananya Kulkarni\n"
            "Pay Period: November 2026\n"
            "Net Salary: 55000"
        ),
    )
    assert res_req_ok.fields["employee_name"].validation_status == "Valid"
    assert res_req_ok.fields["net_salary"].validation_status == "Valid"
    assert res_req_ok.fields["employee_id"].extraction_status == "missing"
    assert res_req_ok.validation_summary.overall_status == "Needs Review"
    assert res_req_ok.validation_summary.invalid_count == 0
    assert "fraudulent" in res_req_ok.validation_summary.note.lower()

    # Required field missing (net_salary & pay_period missing)
    res_missing_req = extract_and_validate_document(
        document_type="Salary Slip",
        raw_text="Employer: Nova Systems Pvt Ltd\nEmployee Name: Ananya Kulkarni",
    )
    codes = {issue.code for issue in res_missing_req.validation_summary.issues}
    assert "missing_required_field" in codes
    assert res_missing_req.validation_summary.overall_status == "Needs Review"


def test_validation_detects_invalid_pan_and_invalid_dates():
    res_bad_pan_dob = extract_and_validate_document(
        document_type="PAN Card",
        raw_text="Name: Rohan Mehta\nPAN: ABC12345\nDate of Birth: 31/02/1996",
    )
    assert res_bad_pan_dob.fields["pan_number"].validation_status == "Invalid"
    assert res_bad_pan_dob.fields["date_of_birth"].validation_status == "Invalid"
    assert res_bad_pan_dob.validation_summary.overall_status == "Invalid"
    codes = {issue.code for issue in res_bad_pan_dob.validation_summary.issues}
    assert "invalid_pan_format" in codes
    assert "invalid_date" in codes

    # Future DOB
    res_future_dob = extract_and_validate_document(
        document_type="PAN Card",
        raw_text="Name: Rohan Mehta\nPAN: ABCDE1234F\nDate of Birth: 15/08/2099",
    )
    assert res_future_dob.fields["date_of_birth"].validation_status == "Invalid"
    assert "future_date" in {i.code for i in res_future_dob.validation_summary.issues}


def test_validation_detects_negative_salary_and_invalid_numeric():
    res_bad_nums = extract_and_validate_document(
        document_type="Salary Slip",
        raw_text=(
            "Employer: Nova Systems\n"
            "Employee Name: Rohan Mehta\n"
            "Pay Period: October 2026\n"
            "Basic Salary: Forty Thousand\n"
            "Net Salary: -15000"
        ),
    )
    assert res_bad_nums.fields["basic_salary"].validation_status == "Invalid"
    assert res_bad_nums.fields["net_salary"].validation_status == "Invalid"
    assert res_bad_nums.validation_summary.overall_status == "Invalid"
    codes = {issue.code for issue in res_bad_nums.validation_summary.issues}
    assert "invalid_numeric_amount" in codes
    assert "negative_salary_value" in codes


def test_validation_detects_inconsistent_period_and_invalid_transactions():
    raw_bank = (
        "Bank Name: Horizon FinBank\n"
        "Account Holder Name: Rohan Mehta\n"
        "Account Number: 123456789012\n"
        "Statement Period: 30 Nov 2026 to 01 Oct 2026\n"
        "Closing Balance: 85000\n"
        "Date Description Debit Credit Balance\n"
        "05-10-2026 Salary Credit 0.00 45000.00 130000.00\n"
        "10-10-2026 Corrupted Row ABC\n"
        "15-10-2026 Weird Double Entry 500.00 200.00 85000.00"
    )
    res = extract_and_validate_document(document_type="Bank Statement", raw_text=raw_bank)
    assert res.fields["account_number_masked"].value == "XXXX9012"
    assert res.fields["statement_period"].validation_status == "Invalid"
    codes = {issue.code for issue in res.validation_summary.issues}
    assert "inconsistent_statement_period" in codes
    assert "invalid_transaction_record" in codes
    assert "transaction_needs_review" in codes
    assert res.validation_summary.overall_status == "Invalid"


def test_validation_detects_low_ocr_confidence_and_conflicting_fields():
    low_conf_ocr = OCRDocumentResult(
        raw_text="Name: RAHUL SHARMA\nABCDE1234F\nDate of Birth: 14/05/1996",
        average_confidence=0.54,
        page_count=1,
        total_detections=3,
        low_confidence_warning=True,
        pages=[
            OCRPageResult(
                page_number=1,
                text="Name: RAHUL SHARMA\nABCDE1234F\nDate of Birth: 14/05/1996",
                average_confidence=0.54,
                detection_count=3,
                detections=[
                    OCRDetection("Name: RAHUL SHARMA", 0.51, [[0, 10], [200, 10], [200, 30], [0, 30]], 1),
                    OCRDetection("ABCDE1234F", 0.58, [[0, 40], [200, 40], [200, 60], [0, 60]], 1),
                    OCRDetection("Date of Birth: 14/05/1996", 0.53, [[0, 70], [200, 70], [200, 90], [0, 90]], 1),
                ],
                quality_metrics={},
                warnings=[],
            )
        ],
        warnings=[],
    )
    res_low = extract_and_validate_document(
        document_type="PAN Card",
        raw_text=low_conf_ocr.raw_text,
        ocr_result=low_conf_ocr,
    )
    assert res_low.validation_summary.overall_status == "Needs Review"
    assert res_low.fields["pan_number"].validation_status == "Needs Review"
    assert "low_ocr_confidence" in {i.code for i in res_low.validation_summary.issues}

    # Conflicting / duplicate values for same field
    res_conflict = extract_and_validate_document(
        document_type="PAN Card",
        raw_text="Name: Rahul Sharma\nName: Rahul Verma\nABCDE1234F\nDate of Birth: 14/05/1996",
    )
    assert len(res_conflict.conflicts) == 1
    assert res_conflict.fields["name"].extraction_status == "ambiguous"
    assert res_conflict.fields["name"].validation_status == "Needs Review"
    assert "duplicate_or_conflicting_field" in {
        i.code for i in res_conflict.validation_summary.issues
    }


def test_manual_correction_and_api_validate_endpoint(sample_docs: dict[str, Path]):
    # Unit-level revalidation when user fills all missing/corrected fields
    reval = revalidate_manual_edits(
        document_type="PAN Card",
        edited_fields={
            "name": "RAHUL SHARMA",
            "pan_number": "abcde1234f",
            "date_of_birth": "14/05/1996",
        },
        ocr_average_confidence=0.86,
    )
    assert reval.manually_edited is True
    assert reval.structured_data.pan_number == "ABCDE1234F"
    assert reval.validation_summary.overall_status == "Valid"

    # End-to-end API flow: analyze PAN Card -> manually correct via /api/documents/validate
    doc_id = None
    try:
        with sample_docs["pan_card_png"].open("rb") as fh:
            analyze_resp = client.post(
                "/api/documents/analyze",
                files={"file": ("pan.png", fh, "image/png")},
            )
        assert analyze_resp.status_code == 200
        analyzed = analyze_resp.json()
        doc_id = analyzed["document_id"]
        assert analyzed["classification"]["predicted_type"] == "PAN Card"
        assert analyzed["extraction"]["structured_data"]["pan_number"] == "ABCDE1234F"

        val_resp = client.post(
            "/api/documents/validate",
            json={
                "document_id": doc_id,
                "document_type": "PAN Card",
                "edited_fields": {
                    "name": "RAHUL SHARMA",
                    "pan_number": "ABCDE1234F",
                    "date_of_birth": "14/05/1996",
                },
                "transactions": [],
            },
        )
        assert val_resp.status_code == 200
        validated = val_resp.json()["extraction"]
        assert validated["manually_edited"] is True
        assert validated["validation_summary"]["overall_status"] == "Valid"
    finally:
        _cleanup_doc_artifacts(doc_id)
