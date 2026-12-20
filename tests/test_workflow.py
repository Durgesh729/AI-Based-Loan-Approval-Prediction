"""Automated tests for sequential document verification, prefilling, security, and cleanup."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as app_module
from app import app
from data.sample_documents.generate_samples import generate_all_samples
from modules.document_processing import (
    OCRDetection,
    OCRDocumentResult,
    OCRPageResult,
    extract_salary_slip,
    mask_pan_number,
)
from modules.loan_prediction import load_artifacts
from modules.workflow import (
    GRADE_INTEREST_RATES,
    SESSION_COOKIE_NAME,
    calculate_age_from_dob,
    cleanup_expired_sessions,
    compute_annual_income,
    compute_loan_to_income_ratio,
    evaluate_risk_grade,
    load_or_create_session,
    save_session,
)


@pytest.fixture(scope="module")
def sample_docs() -> dict[str, Path]:
    return generate_all_samples(PROJECT_ROOT / "data" / "sample_documents")


def _new_client() -> TestClient:
    return TestClient(app)


def _mock_ocr_result(raw_text: str, avg_conf: float = 0.92) -> OCRDocumentResult:
    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    detections = [
        OCRDetection(
            text=ln,
            confidence=avg_conf,
            bbox=[[20, 20 + i * 30], [420, 20 + i * 30], [420, 42 + i * 30], [20, 42 + i * 30]],
            page_number=1,
        )
        for i, ln in enumerate(lines)
    ]
    return OCRDocumentResult(
        raw_text=raw_text,
        average_confidence=avg_conf,
        page_count=1,
        total_detections=len(detections),
        low_confidence_warning=avg_conf < 0.60,
        pages=[
            OCRPageResult(
                page_number=1,
                text=raw_text,
                average_confidence=avg_conf,
                detection_count=len(detections),
                detections=detections,
                quality_metrics={},
                warnings=[],
            )
        ],
        warnings=[],
    )


def _make_dummy_png_bytes() -> bytes:
    from io import BytesIO

    img = Image.new("RGB", (400, 200), color=(255, 255, 255))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_age_calculation_and_frequency_aware_annual_income():
    # Exact birthday boundary tests
    ref = date(2026, 12, 13)
    assert calculate_age_from_dob("14/05/1996", reference_date=ref) == 30
    assert calculate_age_from_dob("13/12/1996", reference_date=ref) == 30
    assert calculate_age_from_dob("14/12/1996", reference_date=ref) == 29

    with pytest.raises(ValueError, match="between 18 and 110"):
        calculate_age_from_dob("01/01/2015", reference_date=ref)

    # Frequency-aware conversion (never assumes monthly silently)
    assert compute_annual_income(45000, "monthly", "INR")["annual_income"] == 540000.0
    assert compute_annual_income(25000, "biweekly", "INR")["annual_income"] == 650000.0
    assert compute_annual_income(10000, "weekly", "INR")["annual_income"] == 520000.0
    assert compute_annual_income(900000, "annual", "INR")["annual_income"] == 900000.0

    with pytest.raises(ValueError, match="Confirmed payment frequency"):
        compute_annual_income(45000, None, "INR")

    with pytest.raises(ValueError, match="Confirmed salary currency"):
        compute_annual_income(45000, "monthly", None)

    # LTI terminology check
    assert compute_loan_to_income_ratio(150000, 540000) == round(150000 / 540000, 4)

    # Salary slip without explicit frequency leaves payment_frequency None
    _, structured_no_freq, _ = extract_salary_slip(
        "ABC CORP\nSALARY SLIP\nEmployee Name: Test User\nPay Period: November 2026\nNet Pay: Rs. 35000"
    )
    assert structured_no_freq.payment_frequency is None
    assert structured_no_freq.currency == "INR"


def test_sequential_workflow_end_to_end_with_real_ocr_and_prefill(sample_docs: dict[str, Path]):
    client = _new_client()
    try:
        # Initial state: Step 1 unlocked, Steps 2/3/4 locked
        init_resp = client.get("/api/workflow/state")
        assert init_resp.status_code == 200
        wf = init_resp.json()["workflow"]
        assert wf["active_step"] == "salary_slip"
        assert wf["steps"]["salary_slip"]["unlocked"] is True
        assert wf["steps"]["bank_statement"]["unlocked"] is False
        assert wf["steps"]["pan_card"]["unlocked"] is False
        assert wf["loan_application_unlocked"] is False

        # Cannot skip ahead to Bank Statement, PAN Card, Prefill, or Submit
        with sample_docs["bank_statement_pdf"].open("rb") as fh:
            skip_bank = client.post(
                "/api/workflow/step/bank_statement/upload",
                files={"file": ("stmt.pdf", fh, "application/pdf")},
            )
        assert skip_bank.status_code == 403

        with sample_docs["pan_card_png"].open("rb") as fh:
            skip_pan = client.post(
                "/api/workflow/step/pan_card/upload",
                files={"file": ("pan.png", fh, "image/png")},
            )
        assert skip_pan.status_code == 403

        assert client.get("/api/workflow/application/prefill").status_code == 403
        assert client.post(
            "/api/workflow/application/submit",
            json={
                "person_home_ownership": "RENT",
                "loan_amnt": 150000,
                "loan_intent": "PERSONAL",
                "person_emp_length": 4.0,
                "cb_person_cred_hist_length": 5,
            },
        ).status_code == 403

        # STEP 1: Upload Salary Slip PDF (real EasyOCR has ~52.5% confidence on Net Monthly Salary line,
        # triggering Situation B review; confirming/revalidating unlocks Save & Continue)
        with sample_docs["salary_slip_pdf"].open("rb") as fh:
            s1_up = client.post(
                "/api/workflow/step/salary_slip/upload",
                files={"file": ("salary.pdf", fh, "application/pdf")},
            )
        assert s1_up.status_code == 200
        s1_body = s1_up.json()
        assert "raw_text" not in s1_body
        s1_step = s1_body["workflow"]["steps"]["salary_slip"]
        assert s1_step["structured_summary"]["employee_name"] == "Rahul Sharma"
        assert s1_step["structured_summary"]["net_salary"] == 45000.0
        assert s1_step["structured_summary"]["payment_frequency"] == "monthly"
        if not s1_step["readiness"]["can_save"]:
            assert client.post("/api/workflow/step/salary_slip/save", json={}).status_code == 422
            fields_for_confirm = {k: v.get("value") for k, v in s1_step["fields"].items()}
            fields_for_confirm["currency"] = fields_for_confirm.get("currency") or "INR"
            s1_reval = client.post(
                "/api/workflow/step/salary_slip/revalidate",
                json={"edited_fields": fields_for_confirm},
            )
            assert s1_reval.status_code == 200
            assert s1_reval.json()["workflow"]["steps"]["salary_slip"]["readiness"]["can_save"] is True

        s1_save = client.post("/api/workflow/step/salary_slip/save", json={})
        assert s1_save.status_code == 200
        assert "Salary Slip Verified Successfully" in s1_save.json()["message"]
        assert s1_save.json()["workflow"]["steps"]["salary_slip"]["verified"] is True
        assert s1_save.json()["workflow"]["steps"]["bank_statement"]["unlocked"] is True
        assert s1_save.json()["workflow"]["steps"]["pan_card"]["unlocked"] is False

        # STEP 2: Upload Bank Statement PDF (confirm if line OCR confidence < 65%)
        with sample_docs["bank_statement_pdf"].open("rb") as fh:
            s2_up = client.post(
                "/api/workflow/step/bank_statement/upload",
                files={"file": ("bank.pdf", fh, "application/pdf")},
            )
        assert s2_up.status_code == 200
        s2_wf = s2_up.json()["workflow"]
        s2_step = s2_wf["steps"]["bank_statement"]
        assert s2_step["structured_summary"]["account_number_masked"] == "XXXX4321"
        if not s2_step["readiness"]["can_save"]:
            s2_reval = client.post(
                "/api/workflow/step/bank_statement/revalidate",
                json={
                    "edited_fields": {
                        k: v.get("value")
                        for k, v in s2_step["fields"].items()
                    }
                },
            )
            assert s2_reval.status_code == 200
            assert s2_reval.json()["workflow"]["steps"]["bank_statement"]["readiness"]["can_save"] is True

        s2_save = client.post("/api/workflow/step/bank_statement/save", json={})
        assert s2_save.status_code == 200
        assert "Bank Statement Verified Successfully" in s2_save.json()["message"]
        assert s2_save.json()["workflow"]["steps"]["pan_card"]["unlocked"] is True
        assert s2_save.json()["workflow"]["loan_application_unlocked"] is False

        # STEP 3: Upload and save PAN Card PNG
        with sample_docs["pan_card_png"].open("rb") as fh:
            s3_up = client.post(
                "/api/workflow/step/pan_card/upload",
                files={"file": ("pan.png", fh, "image/png")},
            )
        assert s3_up.status_code == 200
        s3_wf = s3_up.json()["workflow"]
        assert s3_wf["steps"]["pan_card"]["readiness"]["can_save"] is True
        # Ensure raw PAN is masked in API responses
        assert s3_wf["steps"]["pan_card"]["structured_summary"]["pan_number_masked"] == "XXXXXX234F"
        assert "ABCDE1234F" not in str(s3_wf)

        s3_save = client.post("/api/workflow/step/pan_card/save", json={})
        assert s3_save.status_code == 200
        assert "PAN Card Verified Successfully" in s3_save.json()["message"]
        wf_unlocked = s3_save.json()["workflow"]
        assert wf_unlocked["all_documents_verified"] is True
        assert wf_unlocked["loan_application_unlocked"] is True

        # Page refresh restoration returns verified state & prefilled application
        refresh = client.get("/api/workflow/state").json()["workflow"]
        assert refresh["active_step"] == "loan_application"
        pf = refresh["application"]["prefilled"]
        assert pf["applicant_name"] == "RAHUL SHARMA"
        assert pf["pan_number_masked"] == "XXXXXX234F"
        assert pf["age"] == calculate_age_from_dob("14/05/1996")
        assert pf["payment_frequency"] == "monthly"
        assert pf["annual_income"] == 540000.0
        assert pf["currency"] == "INR"
        assert "ABC TECHNOLOGIES" in pf["employer_name"]
        assert pf["closing_balance"] == 126000.0

        # Controlled prefill correction & consistency check
        bad_pf_edit = client.post(
            "/api/workflow/application/revalidate-prefill",
            json={"date_of_birth": "01/01/2018"},
        )
        assert bad_pf_edit.status_code == 422
        assert client.get("/api/workflow/state").json()["workflow"]["application"]["prefilled"]["age"] == pf["age"]

        # Inconsistent salary edit (net > gross) must be rejected (422)
        bad_salary_edit = client.post(
            "/api/workflow/application/revalidate-prefill",
            json={"net_salary": 50000, "payment_frequency": "monthly"},
        )
        assert bad_salary_edit.status_code == 422

        # Consistent correction updating gross + net passes and updates source & prefill
        good_pf_edit = client.post(
            "/api/workflow/application/revalidate-prefill",
            json={"gross_salary": 53000, "net_salary": 50000, "payment_frequency": "monthly"},
        )
        assert good_pf_edit.status_code == 200
        updated_pf = good_pf_edit.json()["workflow"]["application"]["prefilled"]
        assert updated_pf["annual_income"] == 600000.0
        assert good_pf_edit.json()["workflow"]["steps"]["salary_slip"]["structured_summary"]["net_salary"] == 50000.0

        # Cannot predict via workflow before Loan Application step is completed/saved (400)
        pre_submit_pred = client.post("/api/workflow/application/predict")
        assert pre_submit_pred.status_code == 400

        # Verified session allows direct /predict using INR values (403 remains only for unverified calls)
        pred_verified = client.post(
            "/predict",
            json={
                "id": 11111,
                "person_age": updated_pf["age"],
                "person_income": updated_pf["annual_income"],
                "person_home_ownership": "RENT",
                "person_emp_length": 4.0,
                "loan_intent": "PERSONAL",
                "loan_grade": "C",
                "loan_amnt": 150000,
                "loan_int_rate": 13.49,
                "loan_percent_income": 0.25,
                "cb_person_cred_hist_length": 5,
            },
        )
        assert pred_verified.status_code == 200
        pred_verified_body = pred_verified.json()
        assert pred_verified_body["decision"] in {"Approved", "Rejected"}
        assert "reason" in pred_verified_body and len(pred_verified_body["reason"]) > 15

        # Preview backend risk grade (read-only) before submit
        grade_resp = client.post(
            "/api/workflow/application/grade",
            json={
                "loan_amnt": 150000,
                "person_emp_length": 4.0,
                "cb_person_cred_hist_length": 5,
            },
        )
        assert grade_resp.status_code == 200
        ra = grade_resp.json()["risk_assessment"]
        assert ra["loan_grade"] == "C"
        assert ra["risk_score"] == 34
        assert ra["assigned_interest_rate"] == 13.49
        assert len(ra["breakdown"]) == 4
        assert "not an actual cibil/fico" in ra["disclaimer"].lower()

        # STEP 4: Submit verified loan application in INR (tampered loan_grade/int_rate ignored; prediction ready)
        submit_resp = client.post(
            "/api/workflow/application/submit",
            json={
                "person_home_ownership": "RENT",
                "loan_amnt": 150000,
                "loan_intent": "HOMEIMPROVEMENT",
                "person_emp_length": 4.0,
                "cb_person_cred_hist_length": 5,
                "loan_grade": "A",
                "loan_int_rate": 4.0,
            },
        )
        assert submit_resp.status_code == 200
        sub_app = submit_resp.json()["workflow"]["application"]
        assert sub_app["submitted"] is True
        assert sub_app["computed_metrics"]["loan_to_income_ratio"] == 0.25
        assert sub_app["computed_metrics"]["balance_coverage_ratio"] == round(126000.0 / 150000.0, 4)
        assert sub_app["computed_metrics"]["currency"] == "INR"
        assert sub_app["computed_metrics"]["prediction_enabled"] is True
        assert sub_app["computed_metrics"]["risk_grading_enabled"] is True
        assert sub_app["computed_metrics"]["risk_score"] == 34
        assert sub_app["computed_metrics"]["loan_grade"] == "C"
        assert sub_app["computed_metrics"]["assigned_interest_rate"] == 13.49
        assert len(sub_app["computed_metrics"]["risk_breakdown"]) == 4
        assert sub_app["prediction"] is None

        # STEP 5: Predict Loan button endpoint computes model inputs and saves Approved/Rejected + reason
        wf_pred_resp = client.post("/api/workflow/application/predict")
        assert wf_pred_resp.status_code == 200
        wf_pred = wf_pred_resp.json()["prediction"]
        assert wf_pred["decision"] == "Approved"
        assert wf_pred["currency"] == "INR"
        assert wf_pred["reason"].startswith("Predicted Result: Approved")
        assert len(wf_pred["reason_factors"]) > 0
        assert wf_pred["model_inputs"]["person_income"] == 600000.0
        assert wf_pred["model_inputs"]["loan_amnt"] == 150000.0
        assert wf_pred["model_inputs"]["loan_grade"] == "C"
        assert wf_pred["model_inputs"]["loan_int_rate"] == 13.49
        assert wf_pred["model_inputs"]["loan_percent_income"] == 0.25

        # Refreshing workflow state restores persisted prediction and reason
        restored_pred = client.get("/api/workflow/state").json()["workflow"]["application"]["prediction"]
        assert restored_pred is not None
        assert restored_pred["decision"] == "Approved"
        assert restored_pred["reason"] == wf_pred["reason"]

        # Re-submitting high-risk INR loan clears old prediction and Predict Loan returns Rejected + reason
        resubmit_high = client.post(
            "/api/workflow/application/submit",
            json={
                "person_home_ownership": "RENT",
                "loan_amnt": 420000,
                "loan_intent": "PERSONAL",
                "person_emp_length": 1.0,
                "cb_person_cred_hist_length": 2,
            },
        )
        assert resubmit_high.status_code == 200
        assert resubmit_high.json()["workflow"]["application"]["prediction"] is None

        wf_pred_high = client.post("/api/workflow/application/predict")
        assert wf_pred_high.status_code == 200
        high_pred = wf_pred_high.json()["prediction"]
        assert high_pred["decision"] == "Rejected"
        assert high_pred["reason"].startswith("Predicted Result: Rejected")
        assert len(high_pred["reason_factors"]) > 0
    finally:
        client.post("/api/workflow/reset")


def test_salary_slip_missing_invalid_and_manual_correction_gates(monkeypatch: pytest.MonkeyPatch):
    client = _new_client()
    png_bytes = _make_dummy_png_bytes()
    try:
        # 1. Missing required fields (missing frequency & net_salary) -> blocks save (422)
        monkeypatch.setattr(
            app_module,
            "run_ocr_on_document",
            lambda *args, **kwargs: _mock_ocr_result(
                "ABC TECHNOLOGIES PVT LTD\nSALARY SLIP\nEmployee Name: Meera Nair\nPay Period: November 2026\nBasic Salary: 25000"
            ),
        )
        up1 = client.post(
            "/api/workflow/step/salary_slip/upload",
            files={"file": ("slip1.png", png_bytes, "image/png")},
        )
        assert up1.status_code == 200
        assert up1.json()["workflow"]["steps"]["salary_slip"]["readiness"]["can_save"] is False
        freq_field = up1.json()["workflow"]["steps"]["salary_slip"]["fields"]["payment_frequency"]
        assert freq_field["display_status"] == "Missing"
        assert freq_field["validation_message"] == "Required field 'payment_frequency' is missing."
        save_fail = client.post("/api/workflow/step/salary_slip/save", json={})
        assert save_fail.status_code == 422
        assert save_fail.json()["workflow"]["steps"]["salary_slip"]["verified"] is False
        assert save_fail.json()["workflow"]["steps"]["bank_statement"]["unlocked"] is False

        # 2. Invalid correction (negative salary or missing currency) -> blocks save
        reval_bad = client.post(
            "/api/workflow/step/salary_slip/revalidate",
            json={
                "edited_fields": {
                    "employee_name": "Meera Nair",
                    "employer_name": "ABC TECHNOLOGIES PVT LTD",
                    "pay_period": None,
                    "net_salary": "-40000",
                    "payment_frequency": "monthly",
                    "currency": "INR",
                }
            },
        )
        assert reval_bad.status_code == 200
        assert reval_bad.json()["workflow"]["steps"]["salary_slip"]["readiness"]["can_save"] is False
        assert client.post("/api/workflow/step/salary_slip/save", json={}).status_code == 422

        # Missing currency also blocks save even when net_salary and payment_frequency are valid
        reval_no_cur = client.post(
            "/api/workflow/step/salary_slip/revalidate",
            json={
                "edited_fields": {
                    "employee_name": "Meera Nair",
                    "employer_name": "ABC TECHNOLOGIES PVT LTD",
                    "pay_period": None,
                    "net_salary": "40000",
                    "payment_frequency": "monthly",
                    "currency": None,
                }
            },
        )
        assert reval_no_cur.status_code == 200
        assert reval_no_cur.json()["workflow"]["steps"]["salary_slip"]["readiness"]["can_save"] is False
        assert "currency" in reval_no_cur.json()["workflow"]["steps"]["salary_slip"]["readiness"]["missing_required_fields"]
        assert client.post("/api/workflow/step/salary_slip/save", json={}).status_code == 422

        # 3. Valid manual correction WITHOUT pay_period (pay_period is optional!) -> allows saving
        reval_ok = client.post(
            "/api/workflow/step/salary_slip/revalidate",
            json={
                "edited_fields": {
                    "employee_name": "Meera Nair",
                    "employer_name": "ABC TECHNOLOGIES PVT LTD",
                    "pay_period": None,
                    "net_salary": "40000",
                    "payment_frequency": "monthly",
                    "currency": "INR",
                }
            },
        )
        assert reval_ok.status_code == 200
        assert reval_ok.json()["workflow"]["steps"]["salary_slip"]["readiness"]["can_save"] is True

        save_ok = client.post("/api/workflow/step/salary_slip/save", json={})
        assert save_ok.status_code == 200
        assert save_ok.json()["workflow"]["steps"]["salary_slip"]["verified"] is True
        assert save_ok.json()["workflow"]["steps"]["bank_statement"]["unlocked"] is True
    finally:
        client.post("/api/workflow/reset")


def test_bank_statement_invalid_optional_and_manual_correction(monkeypatch: pytest.MonkeyPatch):
    client = _new_client()
    png_bytes = _make_dummy_png_bytes()
    try:
        # Unlock Step 1 first
        monkeypatch.setattr(
            app_module,
            "run_ocr_on_document",
            lambda *args, **kwargs: _mock_ocr_result(
                "NOVA SYSTEMS PVT LTD\nSALARY SLIP\nEmployee Name: Rohan Mehta\n"
                "Pay Period: October 2026\nNet Monthly Salary: Rs. 50000"
            ),
        )
        client.post("/api/workflow/step/salary_slip/upload", files={"file": ("s.png", png_bytes, "image/png")})
        assert client.post("/api/workflow/step/salary_slip/save", json={}).status_code == 200

        # Upload Bank Statement with inconsistent statement period & missing optional opening_balance/txns
        monkeypatch.setattr(
            app_module,
            "run_ocr_on_document",
            lambda *args, **kwargs: _mock_ocr_result(
                "HDFC BANK - ACCOUNT STATEMENT\n"
                "Account Holder Name: Rohan Mehta\n"
                "Account Number: 123456789012\n"
                "Statement Period: 30 Nov 2026 to 01 Oct 2026\n"
                "Closing Balance: 95000.00"
            ),
        )
        b_up = client.post("/api/workflow/step/bank_statement/upload", files={"file": ("b.png", png_bytes, "image/png")})
        assert b_up.status_code == 200
        assert b_up.json()["workflow"]["steps"]["bank_statement"]["readiness"]["can_save"] is False
        assert client.post("/api/workflow/step/bank_statement/save", json={}).status_code == 422

        # Correct period; optional opening_balance and transactions stay empty and must NOT block save
        b_reval = client.post(
            "/api/workflow/step/bank_statement/revalidate",
            json={
                "edited_fields": {
                    "account_holder_name": "Rohan Mehta",
                    "bank_name": "HDFC BANK",
                    "account_number_masked": "123456789012",
                    "statement_period": "01 Oct 2026 to 30 Nov 2026",
                    "statement_start_date": "01 Oct 2026",
                    "statement_end_date": "30 Nov 2026",
                    "opening_balance": None,
                    "closing_balance": "95000.00",
                }
            },
        )
        assert b_reval.status_code == 200
        assert b_reval.json()["workflow"]["steps"]["bank_statement"]["readiness"]["can_save"] is True
        b_save = client.post("/api/workflow/step/bank_statement/save", json={})
        assert b_save.status_code == 200
        assert b_save.json()["workflow"]["steps"]["bank_statement"]["verified"] is True
        assert b_save.json()["workflow"]["steps"]["pan_card"]["unlocked"] is True
    finally:
        client.post("/api/workflow/reset")


def test_pan_card_invalid_format_dob_and_manual_correction(monkeypatch: pytest.MonkeyPatch):
    client = _new_client()
    png_bytes = _make_dummy_png_bytes()
    try:
        # Step 1
        monkeypatch.setattr(
            app_module,
            "run_ocr_on_document",
            lambda *args, **kwargs: _mock_ocr_result(
                "NOVA SYSTEMS PVT LTD\nSALARY SLIP\nEmployee Name: Rohan Mehta\n"
                "Pay Period: October 2026\nNet Monthly Salary: Rs. 50000"
            ),
        )
        client.post("/api/workflow/step/salary_slip/upload", files={"file": ("s.png", png_bytes, "image/png")})
        assert client.post("/api/workflow/step/salary_slip/save", json={}).status_code == 200

        # Step 2
        monkeypatch.setattr(
            app_module,
            "run_ocr_on_document",
            lambda *args, **kwargs: _mock_ocr_result(
                "HDFC BANK - ACCOUNT STATEMENT\n"
                "Account Holder Name: Rohan Mehta\n"
                "Account Number: 123456789012\n"
                "Statement Period: 01 Oct 2026 to 30 Nov 2026\n"
                "Closing Balance: 95000.00"
            ),
        )
        client.post("/api/workflow/step/bank_statement/upload", files={"file": ("b.png", png_bytes, "image/png")})
        assert client.post("/api/workflow/step/bank_statement/save", json={}).status_code == 200

        # Step 3: Invalid PAN + invalid calendar DOB
        monkeypatch.setattr(
            app_module,
            "run_ocr_on_document",
            lambda *args, **kwargs: _mock_ocr_result(
                "INCOME TAX DEPARTMENT\nGOVT. OF INDIA\nPermanent Account Number\n"
                "PAN: BAD123\nName: Rohan Mehta\nDate of Birth: 31/02/1995"
            ),
        )
        p_up = client.post("/api/workflow/step/pan_card/upload", files={"file": ("p.png", png_bytes, "image/png")})
        assert p_up.status_code == 200
        assert p_up.json()["workflow"]["steps"]["pan_card"]["readiness"]["can_save"] is False
        assert client.post("/api/workflow/step/pan_card/save", json={}).status_code == 422
        assert client.get("/api/workflow/application/prefill").status_code == 403

        # Correct PAN & DOB -> saves and unlocks loan application
        p_reval = client.post(
            "/api/workflow/step/pan_card/revalidate",
            json={
                "edited_fields": {
                    "name": "ROHAN MEHTA",
                    "pan_number": "ABCDE1234F",
                    "date_of_birth": "14/05/1995",
                }
            },
        )
        assert p_reval.status_code == 200
        assert p_reval.json()["workflow"]["steps"]["pan_card"]["readiness"]["can_save"] is True
        p_save = client.post("/api/workflow/step/pan_card/save", json={})
        assert p_save.status_code == 200
        assert p_save.json()["workflow"]["loan_application_unlocked"] is True

        # Editing name afterwards while sending masked placeholder preserves valid PAN
        p_reval_masked = client.post(
            "/api/workflow/step/pan_card/revalidate",
            json={
                "edited_fields": {
                    "name": "ROHAN K MEHTA",
                    "pan_number": mask_pan_number("ABCDE1234F"),
                    "date_of_birth": "14/05/1995",
                }
            },
        )
        assert p_reval_masked.status_code == 200
        assert p_reval_masked.json()["workflow"]["steps"]["pan_card"]["readiness"]["can_save"] is True
        assert client.post("/api/workflow/step/pan_card/save", json={}).status_code == 200
        assert client.get("/api/workflow/application/prefill").json()["prefilled"]["applicant_name"] == "ROHAN K MEHTA"
    finally:
        client.post("/api/workflow/reset")


def test_expired_session_cleanup(tmp_path: Path):
    s_dir = tmp_path / "sessions"
    u_dir = tmp_path / "uploads"
    e_dir = tmp_path / "extracted"
    st_dir = tmp_path / "structured"
    for d in (s_dir, u_dir, e_dir, st_dir):
        d.mkdir(parents=True, exist_ok=True)

    session, _ = load_or_create_session(session_dir=s_dir)
    doc_id = "a" * 32
    session.steps["salary_slip"].document_id = doc_id
    (u_dir / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4")
    (e_dir / f"{doc_id}.json").write_text("{}", encoding="utf-8")
    (st_dir / f"{doc_id}.json").write_text("{}", encoding="utf-8")
    save_session(session, session_dir=s_dir)

    # Expire session artificially
    expired_dt = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    session_file = s_dir / f"{session.session_id}.json"
    raw = session.model_dump()
    raw["expires_at"] = expired_dt
    import json
    session_file.write_text(json.dumps(raw), encoding="utf-8")

    cleaned = cleanup_expired_sessions(s_dir, u_dir, e_dir, st_dir)
    assert cleaned == 1
    assert not session_file.exists()
    assert not (u_dir / f"{doc_id}.pdf").exists()
    assert not (e_dir / f"{doc_id}.json").exists()
    assert not (st_dir / f"{doc_id}.json").exists()


def test_wrong_document_type_upload_blocked_from_saving(monkeypatch: pytest.MonkeyPatch):
    client = _new_client()
    png_bytes = _make_dummy_png_bytes()
    try:
        # Upload a PAN card text onto Step 1 (Salary Slip) -> classification mismatch blocks saving
        monkeypatch.setattr(
            app_module,
            "run_ocr_on_document",
            lambda *args, **kwargs: _mock_ocr_result(
                "INCOME TAX DEPARTMENT\nGOVT. OF INDIA\nPermanent Account Number\n"
                "ABCDE1234F\nName\nRAHUL SHARMA\nDate of Birth\n14/05/1996"
            ),
        )
        up = client.post(
            "/api/workflow/step/salary_slip/upload",
            files={"file": ("wrong.png", png_bytes, "image/png")},
        )
        assert up.status_code == 200
        step_state = up.json()["workflow"]["steps"]["salary_slip"]
        assert step_state["classification"]["predicted_type"] == "PAN Card"
        assert step_state["readiness"]["classification_matches"] is False
        assert step_state["readiness"]["can_save"] is False
        assert client.post("/api/workflow/step/salary_slip/save", json={}).status_code == 422
    finally:
        client.post("/api/workflow/reset")


def test_risk_grading_methodology_all_grades_and_gating():
    artifacts = load_artifacts()
    allowed_grades = set(artifacts.grade_encoder.classes_)

    # 1. Verify /api/workflow/application/grade blocks unverified sessions (403)
    client = _new_client()
    try:
        resp = client.post(
            "/api/workflow/application/grade",
            json={
                "loan_amnt": 100000,
                "person_emp_length": 5.0,
                "cb_person_cred_hist_length": 5,
            },
        )
        assert resp.status_code == 403
    finally:
        client.post("/api/workflow/reset")

    # 2. Verify all 7 grades (A-G) under approved thresholds (18, 32, 46, 58, 70, 82)
    cases = [
        # (loan, inc, bal, emp, hist, expected_score, expected_grade)
        (100000, 1200000, 80000, 10.0, 8, 0, "A"),     # 0+0+0+0 = 0 <= 18
        (150000, 1000000, 50000, 5.0, 5, 23, "B"),     # 10+4+5+4 = 23 <= 32
        (150000, 600000, 126000, 4.0, 5, 34, "C"),     # 20+10+0+4 = 34 <= 46
        (210000, 600000, 60000, 5.0, 4, 51, "D"),      # 38+4+5+4 = 51 <= 58
        (210000, 600000, 15000, 3.0, 4, 67, "E"),      # 38+10+15+4 = 67 <= 70
        (210000, 600000, 15000, 1.0, 4, 77, "F"),      # 38+20+15+4 = 77 <= 82
        (250000, 400000, 2000, 1.0, 2, 100, "G"),      # 50+20+20+10 = 100 > 82
    ]
    for loan, inc, bal, emp, hist, exp_score, exp_grade in cases:
        res = evaluate_risk_grade(
            loan_amnt=loan,
            annual_income=inc,
            closing_balance=bal,
            person_emp_length=emp,
            cb_person_cred_hist_length=hist,
        )
        assert res.risk_score == exp_score
        assert res.loan_grade == exp_grade
        assert res.loan_grade in allowed_grades
        assert res.assigned_interest_rate == GRADE_INTEREST_RATES[exp_grade]
        assert sum(b.points for b in res.breakdown) == res.risk_score
        assert "not an actual cibil/fico" in res.disclaimer.lower()


def test_workflow_predict_endpoint_gates_and_reasons():
    client = _new_client()
    try:
        # Unverified session cannot call /api/workflow/application/predict (403)
        unverified_resp = client.post("/api/workflow/application/predict")
        assert unverified_resp.status_code == 403
    finally:
        client.post("/api/workflow/reset")


def test_ui_uses_choose_dropdowns_hides_lti_and_direct_predict_works(monkeypatch: pytest.MonkeyPatch):
    client = _new_client()
    png_bytes = _make_dummy_png_bytes()
    try:
        home = client.get("/")
        assert home.status_code == 200
        html = home.text
        # 1) Payment values are typed inputs; dates & time periods use choose dropdowns
        assert '<input type="number" id="f_loan_amnt"' in html
        assert '<select id="f_emp_length"' in html
        assert '<select id="f_cred_hist"' in html
        assert "NUMERIC_DOC_FIELDS" not in html
        assert "parseStatementPeriodParts" in html
        assert "parseMonthYearParts" in html
        assert "buildDateSelectControls" in html
        # 2) Currency defaults to INR and is hidden from user
        assert "filter((k) => k !== 'currency')" in html
        assert "edited.currency = 'INR'" in html
        assert "-- Select Currency --" not in html
        # 3) Hidden Loan-to-Income Ratio input box
        assert "Loan-to-Income Ratio (loan_to_income_ratio)" not in html
        assert 'id="f_lti_display"' not in html
        # 4) Removed Save Verified Application; direct Predict Loan & risk assessment functions present
        assert "Save Verified Application" not in html
        assert 'id="submitLoanBtn"' not in html
        assert 'id="submissionSummaryCard"' not in html
        assert 'id="predictLoanBtn"' in html
        assert "function renderRiskAssessment(" in html
        assert "async function requestBackendRiskGrade(" in html
        # 5) FinCredix landing page & redirect to /prediction-result
        assert 'id="landingPageView"' in html
        assert 'id="workflowAppView"' in html
        assert "FinCredix" in html
        assert "Finwave" not in html
        assert "AI Risk Engine" not in html
        assert "Finance Made Simple." in html
        assert "window.location.href = '/prediction-result';" in html
        assert "Step 4" not in html

        # Visiting /prediction-result before prediction redirects cleanly to /
        pre_res_page = client.get("/prediction-result", follow_redirects=False)
        assert pre_res_page.status_code == 303
        assert pre_res_page.headers["location"] == "/"

        # Upload Salary Slip WITHOUT explicit currency token -> backend defaults currency to INR
        monkeypatch.setattr(
            app_module,
            "run_ocr_on_document",
            lambda *args, **kwargs: _mock_ocr_result(
                "NOVA SYSTEMS PVT LTD\nSALARY SLIP\nEmployee Name: Rohan Mehta\n"
                "Pay Period: October 2026\nNet Monthly Salary: 50000"
            ),
        )
        s1_up = client.post("/api/workflow/step/salary_slip/upload", files={"file": ("s.png", png_bytes, "image/png")})
        assert s1_up.status_code == 200
        assert s1_up.json()["workflow"]["steps"]["salary_slip"]["fields"]["currency"]["value"] == "INR"
        assert client.post("/api/workflow/step/salary_slip/save", json={}).status_code == 200

        monkeypatch.setattr(
            app_module,
            "run_ocr_on_document",
            lambda *args, **kwargs: _mock_ocr_result(
                "HDFC BANK - ACCOUNT STATEMENT\n"
                "Account Holder Name: Rohan Mehta\n"
                "Account Number: 123456789012\n"
                "Statement Period: 01/10/2026 to 30/11/2026\n"
                "Closing Balance: 95000.00"
            ),
        )
        client.post("/api/workflow/step/bank_statement/upload", files={"file": ("b.png", png_bytes, "image/png")})
        assert client.post("/api/workflow/step/bank_statement/save", json={}).status_code == 200

        monkeypatch.setattr(
            app_module,
            "run_ocr_on_document",
            lambda *args, **kwargs: _mock_ocr_result(
                "INCOME TAX DEPARTMENT\nGOVT. OF INDIA\nPermanent Account Number\n"
                "PAN: ABCDE1234F\nName: ROHAN MEHTA\nDate of Birth: 14/05/1995"
            ),
        )
        client.post("/api/workflow/step/pan_card/upload", files={"file": ("p.png", png_bytes, "image/png")})
        assert client.post("/api/workflow/step/pan_card/save", json={}).status_code == 200

        # Predict directly with payload (no /submit step required)
        direct_pred = client.post(
            "/api/workflow/application/predict",
            json={
                "person_home_ownership": "RENT",
                "loan_amnt": 150000,
                "loan_intent": "PERSONAL",
                "person_emp_length": 4.0,
                "cb_person_cred_hist_length": 5,
            },
        )
        assert direct_pred.status_code == 200
        body = direct_pred.json()
        assert body["status"] == "success"
        assert body["prediction"]["decision"] in {"Approved", "Rejected"}
        assert body["workflow"]["application"]["computed_metrics"]["loan_to_income_ratio"] == 0.25
        assert body["workflow"]["application"]["prediction"]["decision"] == body["prediction"]["decision"]

        # New premium prediction result page renders full decision and factors
        res_page = client.get("/prediction-result")
        assert res_page.status_code == 200
        assert "FinCredix" in res_page.text
        assert "Finwave" not in res_page.text
        assert body["prediction"]["prediction"] in res_page.text
        assert "Key Model Decision Factors" in res_page.text
        assert "Risk Scorecard Breakdown" in res_page.text
        assert "ROHAN MEHTA" in res_page.text
    finally:
        client.post("/api/workflow/reset")
