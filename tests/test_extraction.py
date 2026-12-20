"""Phase 2 tests for rule-based classification, Regex extraction, Pydantic schemas, and FastAPI routes."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app
from data.sample_documents.generate_samples import generate_all_samples
from modules.document_processing import (
    BankStatementData,
    DocumentClassificationResult,
    PANCardData,
    SalarySlipData,
    apply_manual_classification_override,
    classify_document,
    extract_and_validate_document,
    extract_bank_statement,
    extract_pan_card,
    extract_salary_slip,
    mask_account_number,
    run_ocr_on_document,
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


# =========================================================
# PHASE 2.1: DOCUMENT CLASSIFICATION TESTS
# =========================================================


def test_classification_supported_and_unknown_documents():
    salary_cls = classify_document(
        "ABC TECHNOLOGIES PVT LTD\nSALARY SLIP - NOVEMBER 2026\n"
        "Employee Name: Rahul Sharma\nBasic Salary: 28000\nNet Monthly Salary: 45000",
        ocr_average_confidence=0.90,
    )
    assert salary_cls.predicted_type == "Salary Slip"
    assert salary_cls.effective_type == "Salary Slip"
    assert salary_cls.match_strength in {"Strong", "Moderate"}
    assert "not a calibrated probability" in salary_cls.disclaimer.lower()

    bank_cls = classify_document(
        "HORIZON FINBANK - ACCOUNT STATEMENT\nAccount Holder Name: Rahul Sharma\n"
        "Account Number: XXXX XXXX 4321\nStatement Period: 01 Oct 2026 to 30 Nov 2026\n"
        "Opening Balance: 62500.00\nClosing Balance: 126000.00",
        ocr_average_confidence=0.90,
    )
    assert bank_cls.predicted_type == "Bank Statement"

    pan_cls = classify_document(
        "INCOME TAX DEPARTMENT\nGOVT. OF INDIA\nPermanent Account Number Card\n"
        "ABCDE1234F\nName\nRAHUL SHARMA\nDate of Birth\n14/05/1996",
        ocr_average_confidence=0.86,
    )
    assert pan_cls.predicted_type == "PAN Card"

    unknown_cls = classify_document(
        "GREENMART SUPERMARKET RECEIPT\nApples 2kg: 240\nTotal Paid Cash: 300",
        ocr_average_confidence=0.92,
    )
    assert unknown_cls.predicted_type == "Unknown Document"
    assert unknown_cls.manual_confirmation_required is True


def test_misclassification_ambiguity_and_manual_override():
    ambiguous_text = (
        "Account Statement\nSalary Credit 45000\n"
        "Employee Name: Rahul Sharma\nNet Salary: 45000\nClosing Balance: 90000"
    )
    cls_res = classify_document(ambiguous_text, ocr_average_confidence=0.52)
    assert cls_res.manual_confirmation_required is True
    assert len(cls_res.warnings) >= 1

    overridden = apply_manual_classification_override(cls_res, "Bank Statement")
    assert overridden.effective_type == "Bank Statement"
    assert overridden.manual_confirmation_required is False
    if cls_res.predicted_type != "Bank Statement":
        assert overridden.manually_corrected is True


# =========================================================
# PHASE 2.2: REGEX EXTRACTION ON REAL OCR & RAW TEXT
# =========================================================


def test_regex_extraction_on_synthetic_salary_slip_pdf(sample_docs: dict[str, Path]):
    ocr_res = run_ocr_on_document(sample_docs["salary_slip_pdf"])
    cls_res = classify_document(ocr_res.raw_text, ocr_res.average_confidence)
    assert cls_res.predicted_type == "Salary Slip"

    fields, structured, conflicts = extract_salary_slip(ocr_res.raw_text, ocr_result=ocr_res)
    assert conflicts == []
    assert structured.employee_name == "Rahul Sharma"
    assert "ABC TECHNOLOGIES" in (structured.employer_name or "")
    assert structured.employee_id == "EMP1023"
    assert structured.pay_period == "November 2026"
    assert structured.basic_salary == 28000.0
    assert structured.gross_salary == 48000.0
    assert structured.deductions == 3000.0
    assert structured.net_salary == 45000.0
    assert fields["net_salary"].source_text is not None
    assert fields["net_salary"].ocr_confidence is not None


def test_regex_extraction_on_synthetic_bank_statement_pdf(sample_docs: dict[str, Path]):
    ocr_res = run_ocr_on_document(sample_docs["bank_statement_pdf"])
    cls_res = classify_document(ocr_res.raw_text, ocr_res.average_confidence)
    assert cls_res.predicted_type == "Bank Statement"

    fields, structured, txns, _ = extract_bank_statement(ocr_res.raw_text, ocr_result=ocr_res)
    assert structured.account_holder_name == "Rahul Sharma"
    assert "HORIZON FINBANK" in (structured.bank_name or "").upper()
    assert structured.account_number_masked == "XXXX4321"
    assert structured.statement_period == "01 Oct 2026 to 30 Nov 2026"
    assert structured.closing_balance == 126000.0
    assert len(txns) == 4
    assert txns[0].credit_amount == 45000.0
    assert txns[1].debit_amount == 18000.0
    assert fields["account_number_masked"].value == "XXXX4321"


def test_regex_extraction_on_synthetic_pan_card_png(sample_docs: dict[str, Path]):
    ocr_res = run_ocr_on_document(sample_docs["pan_card_png"])
    cls_res = classify_document(ocr_res.raw_text, ocr_res.average_confidence)
    assert cls_res.predicted_type == "PAN Card"

    fields, structured, _ = extract_pan_card(ocr_res.raw_text, ocr_result=ocr_res)
    assert structured.name == "RAHUL SHARMA"
    assert structured.pan_number == "ABCDE1234F"
    assert structured.date_of_birth == "14/05/1996"
    assert fields["pan_number"].source_text == "ABCDE1234F"


def test_missing_fields_return_null_never_invented():
    fields, structured, _ = extract_salary_slip(
        "SALARY SLIP\nEmployee Name: Test Applicant\nNet Salary: 30000"
    )
    assert structured.employee_name == "Test Applicant"
    assert structured.net_salary == 30000.0
    assert structured.employee_id is None
    assert structured.basic_salary is None
    assert structured.gross_salary is None
    assert structured.deductions is None
    assert fields["employee_id"].value is None
    assert fields["employee_id"].extraction_status == "missing"

    assert mask_account_number("123456789012") == "XXXX9012"


# =========================================================
# PHASE 2.3: PYDANTIC SCHEMA TESTS
# =========================================================


def test_pydantic_schemas_optional_fields_and_strict_checks():
    # Missing optional fields should NOT reject the document schema
    partial_salary = SalarySlipData(employee_name="Asha Rao", net_salary=40000)
    assert partial_salary.employee_id is None
    assert partial_salary.deductions is None

    partial_bank = BankStatementData(account_holder_name="Asha Rao")
    assert partial_bank.transactions == []

    partial_pan = PANCardData(pan_number="abcde1234f")
    assert partial_pan.pan_number == "ABCDE1234F"
    assert partial_pan.date_of_birth is None

    # Invalid values raise ValidationError on strict schema construction
    with pytest.raises(ValidationError):
        SalarySlipData(net_salary=-5000)

    with pytest.raises(ValidationError):
        PANCardData(pan_number="INVALID123")

    with pytest.raises(ValidationError):
        PANCardData(date_of_birth="31/02/1996")


# =========================================================
# PHASE 2.5 / API INTEGRATION TESTS (NO PREDICTION FORWARDING)
# =========================================================


def test_analyze_and_manual_reextract_api_end_to_end(sample_docs: dict[str, Path]):
    doc_id = None
    try:
        with sample_docs["unknown_receipt_png"].open("rb") as fh:
            resp = client.post(
                "/api/documents/analyze",
                files={"file": ("receipt.png", fh, "image/png")},
            )
        assert resp.status_code == 200
        data = resp.json()
        doc_id = data["document_id"]
        assert data["classification"]["predicted_type"] == "Unknown Document"
        assert data["classification"]["manual_confirmation_required"] is True
        assert data["extraction"]["validation_summary"]["overall_status"] == "Needs Review"

        # User manually overrides document type without re-running OCR
        re_resp = client.post(
            "/api/documents/reextract",
            json={"document_id": doc_id, "document_type": "Salary Slip"},
        )
        assert re_resp.status_code == 200
        re_data = re_resp.json()
        assert re_data["classification"]["effective_type"] == "Salary Slip"
        assert re_data["classification"]["manually_corrected"] is True
        # Missing required salary fields stay null and flagged Needs Review
        assert re_data["extraction"]["structured_data"]["net_salary"] is None
        assert re_data["extraction"]["validation_summary"]["overall_status"] == "Needs Review"
    finally:
        _cleanup_doc_artifacts(doc_id)


# =========================================================
# REAL-WORLD MULTI-COLUMN & OCR VARIATION TESTS (ALL 3 DOCS)
# =========================================================


def _get_test_font(size: int):
    for font_name in ("arial.ttf", "DejaVuSans.ttf", "calibri.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def test_real_world_two_column_salary_slip_and_ocr_image(tmp_path: Path):
    # 1. Text/token layout matching SAG Infotech 2-column payslip with OCR dot-thousands
    text_slip = (
        "SAG INFOTECH PV LTD\n"
        "PAY SLIP\n"
        "Employee Name   ABC   Code   0004\n"
        "DOJ   01/04/2021   Designation   Analyst\n"
        "Earnings   Amount Rs.   Deductions   Amount Rs.\n"
        "BASIC SALARY   6,989.00   PF   1,800.00\n"
        "Total Earnings   15.673.00   Total Deductions   1,.800.00\n"
        "Net Pay   Rs.13.873.00\n"
        "Employer's Contribution (CTC)\n"
    )
    fields, structured, _ = extract_salary_slip(text_slip)
    assert structured.employer_name == "SAG INFOTECH PV LTD"
    assert structured.employee_name == "ABC"
    assert structured.employee_id == "0004"
    assert structured.pay_period is None  # Must NOT confuse DOJ with pay_period
    assert structured.basic_salary == 6989.0
    assert structured.gross_salary == 15673.0
    assert structured.deductions == 1800.0
    assert structured.net_salary == 13873.0
    assert fields["deductions"].validation_status == "Valid"

    # 2. Compact 2-column payslip image processed end-to-end through 2x upscaling + EasyOCR
    img = Image.new("RGB", (760, 560), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    h_font = _get_test_font(22)
    b_font = _get_test_font(16)

    draw.text((220, 20), "APEX FINTECH PVT LTD", fill=(0, 0, 0), font=h_font)
    draw.text((295, 52), "PAY SLIP", fill=(0, 0, 0), font=h_font)
    draw.line([(30, 88), (730, 88)], fill=(0, 0, 0), width=2)
    draw.text((40, 105), "Employee Name", fill=(0, 0, 0), font=b_font)
    draw.text((195, 105), "Meera Nair", fill=(0, 0, 0), font=b_font)
    draw.text((440, 105), "Code", fill=(0, 0, 0), font=b_font)
    draw.text((545, 105), "EMP409", fill=(0, 0, 0), font=b_font)

    draw.text((40, 145), "Pay Period", fill=(0, 0, 0), font=b_font)
    draw.text((195, 145), "November 2026", fill=(0, 0, 0), font=b_font)

    draw.text((40, 205), "Earnings", fill=(0, 0, 0), font=b_font)
    draw.text((250, 205), "Amount Rs.", fill=(0, 0, 0), font=b_font)
    draw.text((420, 205), "Deductions", fill=(0, 0, 0), font=b_font)
    draw.text((610, 205), "Amount Rs.", fill=(0, 0, 0), font=b_font)

    draw.text((40, 240), "BASIC SALARY", fill=(0, 0, 0), font=b_font)
    draw.text((250, 240), "25,000.00", fill=(0, 0, 0), font=b_font)
    draw.text((420, 240), "PF", fill=(0, 0, 0), font=b_font)
    draw.text((610, 240), "2,000.00", fill=(0, 0, 0), font=b_font)

    draw.text((40, 285), "Total Earnings", fill=(0, 0, 0), font=b_font)
    draw.text((250, 285), "42,000.00", fill=(0, 0, 0), font=b_font)
    draw.text((420, 285), "Total Deductions", fill=(0, 0, 0), font=b_font)
    draw.text((610, 285), "2,000.00", fill=(0, 0, 0), font=b_font)

    draw.text((40, 340), "Net Pay", fill=(0, 0, 0), font=b_font)
    draw.text((195, 340), "Rs. 40,000.00", fill=(0, 0, 0), font=b_font)

    slip_path = tmp_path / "compact_two_col_slip.png"
    img.save(slip_path)

    ocr_res = run_ocr_on_document(slip_path)
    cls_res = classify_document(ocr_res.raw_text, ocr_res.average_confidence)
    assert cls_res.predicted_type == "Salary Slip"
    _, ocr_structured, _ = extract_salary_slip(ocr_res.raw_text, ocr_result=ocr_res)
    assert ocr_structured.employee_name == "Meera Nair"
    assert ocr_structured.employee_id in {"EMP409", "EMP4O9"}
    assert ocr_structured.pay_period == "November 2026"
    assert ocr_structured.basic_salary == 25000.0
    assert ocr_structured.gross_salary == 42000.0
    assert ocr_structured.deductions == 2000.0
    assert ocr_structured.net_salary == 40000.0


def test_real_world_pan_card_variations_and_ocr_image(tmp_path: Path):
    # 1. Modern unlabeled PAN layout with Father's Name + spaced PAN + spaced DOB
    pan_text = (
        "INCOME TAX DEPARTMENT\n"
        "GOVT. OF INDIA\n"
        "Permanent Account Number Card\n"
        "ABCDE 1234 F\n"
        "ANANYA KULKARNI\n"
        "Father's Name\n"
        "KIRAN KULKARNI\n"
        "Date of Birth\n"
        "14 / 05 / 1996\n"
    )
    _, structured, _ = extract_pan_card(pan_text)
    assert structured.pan_number == "ABCDE1234F"
    assert structured.name == "ANANYA KULKARNI"
    assert structured.date_of_birth == "14/05/1996"

    # 2. Modern PAN image without "Name" label before applicant name
    img = Image.new("RGB", (900, 560), color=(232, 241, 250))
    draw = ImageDraw.Draw(img)
    title_f = _get_test_font(28)
    val_f = _get_test_font(26)
    lbl_f = _get_test_font(20)

    draw.text((40, 35), "INCOME TAX DEPARTMENT   GOVT. OF INDIA", fill=(20, 45, 95), font=title_f)
    draw.text((40, 105), "Permanent Account Number Card", fill=(30, 50, 80), font=lbl_f)
    draw.text((40, 150), "PQRST6789K", fill=(10, 10, 10), font=title_f)
    draw.text((40, 230), "VIKRAM DESAI", fill=(10, 10, 10), font=val_f)
    draw.text((40, 290), "Father's Name", fill=(70, 70, 70), font=lbl_f)
    draw.text((40, 325), "SURESH DESAI", fill=(10, 10, 10), font=val_f)
    draw.text((40, 395), "Date of Birth", fill=(70, 70, 70), font=lbl_f)
    draw.text((40, 430), "22/08/1994", fill=(10, 10, 10), font=val_f)

    pan_img = tmp_path / "modern_pan.png"
    img.save(pan_img)

    ocr_res = run_ocr_on_document(pan_img)
    cls_res = classify_document(ocr_res.raw_text, ocr_res.average_confidence)
    assert cls_res.predicted_type == "PAN Card"
    _, ocr_pan, _ = extract_pan_card(ocr_res.raw_text, ocr_result=ocr_res)
    assert ocr_pan.pan_number == "PQRST6789K"
    assert ocr_pan.name == "VIKRAM DESAI"
    assert ocr_pan.date_of_birth == "22/08/1994"


def test_real_world_bank_statement_variations_and_ocr_image(tmp_path: Path):
    # 1. Two-column header, Withdrawal/Deposit columns, '-' placeholder, Cr/Dr, Indian commas
    bank_text = (
        "HDFC BANK - ACCOUNT STATEMENT\n"
        "Account Holder Name: Vikram Desai   IFSC: HDFC0001234\n"
        "Account Number: 50100045678912   Branch: Pune Main\n"
        "Statement from 01-10-2026 to 30-11-2026\n"
        "Date   Particulars   Withdrawal   Deposit   Balance\n"
        "05-10-2026   NEFT SALARY   -   45,000.00   1,07,500.00\n"
        "12-10-2026   UPI/RENT   18,000.00   -   89,500.00\n"
        "18-10-2026   POS GROCERY   1,250.00 Dr   88,250.00 Cr\n"
        "Closing Balance 88,250.00 Cr\n"
    )
    fields, structured, txns, _ = extract_bank_statement(bank_text)
    assert structured.account_holder_name == "Vikram Desai"
    assert "HDFC BANK" in (structured.bank_name or "").upper()
    assert structured.account_number_masked == "XXXX8912"
    assert structured.statement_period == "01-10-2026 to 30-11-2026"
    assert structured.closing_balance == 88250.0
    assert len(txns) == 3
    assert txns[0].credit_amount == 45000.0 and txns[0].debit_amount == 0.0
    assert txns[1].debit_amount == 18000.0 and txns[1].credit_amount == 0.0
    assert txns[2].debit_amount == 1250.0 and txns[2].balance == 88250.0

    # 2. Rendered Indian Bank Statement PNG run end-to-end through EasyOCR
    img = Image.new("RGB", (1150, 680), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    h_font = _get_test_font(24)
    b_font = _get_test_font(18)

    draw.text((40, 28), "ICICI BANK - STATEMENT OF ACCOUNT", fill=(0, 0, 0), font=h_font)
    draw.text((40, 82), "Account Holder Name: Ananya Kulkarni", fill=(0, 0, 0), font=b_font)
    draw.text((620, 82), "IFSC: ICIC0000456", fill=(0, 0, 0), font=b_font)
    draw.text((40, 120), "Account Number: 000405009876", fill=(0, 0, 0), font=b_font)
    draw.text((40, 158), "Statement Period: 01 Oct 2026 to 30 Nov 2026", fill=(0, 0, 0), font=b_font)

    draw.line([(40, 205), (1100, 205)], fill=(0, 0, 0), width=2)
    draw.text((40, 220), "Date", fill=(0, 0, 0), font=b_font)
    draw.text((210, 220), "Particulars", fill=(0, 0, 0), font=b_font)
    draw.text((560, 220), "Withdrawal", fill=(0, 0, 0), font=b_font)
    draw.text((760, 220), "Deposit", fill=(0, 0, 0), font=b_font)
    draw.text((940, 220), "Balance", fill=(0, 0, 0), font=b_font)

    draw.text((40, 268), "05-10-2026", fill=(0, 0, 0), font=b_font)
    draw.text((210, 268), "SALARY CREDIT", fill=(0, 0, 0), font=b_font)
    draw.text((560, 268), "0.00", fill=(0, 0, 0), font=b_font)
    draw.text((760, 268), "52000.00", fill=(0, 0, 0), font=b_font)
    draw.text((940, 268), "112000.00", fill=(0, 0, 0), font=b_font)

    draw.text((40, 316), "15-10-2026", fill=(0, 0, 0), font=b_font)
    draw.text((210, 316), "HOUSE RENT", fill=(0, 0, 0), font=b_font)
    draw.text((560, 316), "18000.00", fill=(0, 0, 0), font=b_font)
    draw.text((760, 316), "0.00", fill=(0, 0, 0), font=b_font)
    draw.text((940, 316), "94000.00", fill=(0, 0, 0), font=b_font)

    draw.text((40, 410), "Closing Balance: 94000.00", fill=(0, 0, 0), font=b_font)

    bank_img = tmp_path / "indian_bank_stmt.png"
    img.save(bank_img)

    ocr_res = run_ocr_on_document(bank_img)
    cls_res = classify_document(ocr_res.raw_text, ocr_res.average_confidence)
    assert cls_res.predicted_type == "Bank Statement"
    _, ocr_bank, ocr_txns, _ = extract_bank_statement(ocr_res.raw_text, ocr_result=ocr_res)
    assert ocr_bank.account_holder_name == "Ananya Kulkarni"
    assert "ICICI BANK" in (ocr_bank.bank_name or "").upper()
    assert ocr_bank.account_number_masked == "XXXX9876"
    assert ocr_bank.statement_period == "01 Oct 2026 to 30 Nov 2026"
    assert ocr_bank.closing_balance == 94000.0
    assert len(ocr_txns) == 2
    assert ocr_txns[0].credit_amount == 52000.0
    assert ocr_txns[1].debit_amount == 18000.0


def test_real_world_sbi_column_layout_ocr_quirks_and_rendered_image(tmp_path: Path):
    def _box(x1: float, y1: float, x2: float, y2: float, text: str, conf: float = 0.85) -> dict:
        return {
            "text": text,
            "confidence": conf,
            "bbox": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        }

    # 1. Mock EasyOCR detections reproducing SBI tabular layout, OCR typos, wrapped dates,
    #    merged Value Date + Description tokens, Cheque/Ref column numbers, and Balance as on start date.
    detections = [
        _box(160, 40, 440, 75, "State Bank of India", 0.90),
        _box(78, 120, 224, 145, "Account Namc", 0.78),
        _box(342, 120, 538, 145, "Mr. ARJUN VERMA", 0.72),
        _box(78, 165, 244, 190, "Account Numbcr", 0.82),
        _box(348, 165, 554, 190, "00000031897651905", 0.94),
        _box(80, 210, 330, 235, "Balance as on 1 Jan 2025", 0.88),
        _box(346, 210, 448, 235, "26,066.00", 0.92),
        _box(80, 255, 730, 282, "Account Statement from 1 Jan 2025 t0 30 Jun 2025", 0.80),
        # Two-line wrapped table header ("Value" + "Date", "Ref No ICheque" + "No:", "Debith")
        _box(84, 310, 190, 332, "Txn Date", 0.92),
        _box(207, 310, 276, 332, "Value", 0.91),
        _box(332, 310, 466, 332, "Description", 0.93),
        _box(642, 310, 822, 332, "Ref No ICheque", 0.88),
        _box(908, 310, 974, 332, "Debith", 0.95),
        _box(1048, 310, 1122, 332, "Credit", 0.95),
        _box(1212, 310, 1308, 332, "Balance", 0.96),
        _box(208, 338, 266, 358, "Date", 0.91),
        _box(642, 338, 686, 358, "No:", 0.90),
        # Row 1: Ref/Cheque no must NOT be read as Debit; Balance must stay Balance
        _box(92, 380, 206, 404, "2 Jan 2025", 0.89),
        _box(220, 380, 532, 404, "2 Jan 2025 TO CLEARING-HDF", 0.86),
        _box(542, 380, 634, 404, "VERMA-", 0.85),
        _box(640, 380, 718, 404, "315604", 0.93),
        _box(872, 380, 974, 404, "15,000.00", 0.94),
        _box(1208, 380, 1308, 404, "11,066.00", 0.95),
        _box(330, 412, 408, 434, "315604", 0.91),
        # Row 2: Clipped leading day in Txn Date ("Jan 2025") recovered from Value Date + pipe numeric
        _box(112, 455, 206, 479, "Jan 2025", 0.84),
        _box(220, 455, 540, 479, "4 Jan 2025 ATM WDL-ATM 0684", 0.87),
        _box(902, 455, 974, 479, "900.00|", 0.89),
        _box(1208, 455, 1308, 479, "10,166.00", 0.94),
        _box(332, 487, 510, 509, "DAKSHINESWAR IND-", 0.86),
        # Row 3: Wrapped 2-line year ("12 Jan" + "2025"), "1,4OO.00" -> 1400, "7.246.00" -> 7246
        _box(136, 530, 204, 554, "12 Jan", 0.88),
        _box(260, 530, 586, 554, "12 Jan ATM WDL-ATM 6422", 0.88),
        _box(888, 530, 974, 554, "1,4OO.00", 0.84),
        _box(1218, 530, 1308, 554, "7.246.00", 0.86),
        _box(150, 562, 204, 584, "2025", 0.92),
        _box(274, 562, 538, 584, "2025MANICKTALA WB IN-", 0.83),
        # Row 4: Wrapped Salary Credit transaction
        _box(134, 605, 204, 629, "31 Jan", 0.90),
        _box(258, 605, 592, 629, "31 Jan BULK POSTING-SALARY-", 0.86),
        _box(1020, 605, 1122, 629, "26,448.00", 0.94),
        _box(1206, 605, 1308, 629, "33,694.00", 0.93),
        _box(150, 637, 204, 659, "2025", 0.91),
        _box(274, 637, 328, 659, "2025", 0.90),
        # Row 5: Clipped day in BOTH Txn Date & Value Date ("Feb 2025") -> flagged Invalid, never fabricated
        _box(108, 680, 206, 704, "Feb 2025|", 0.85),
        _box(232, 680, 532, 704, "Feb 2025 TO CLEARING HDF", 0.84),
        _box(642, 680, 720, 704, "657020", 0.92),
        _box(872, 680, 974, 704, "20,000.00", 0.93),
        _box(1208, 680, 1308, 704, "13,694.00", 0.93),
        _box(332, 712, 408, 734, "657020", 0.91),
        # Row 6: OCR month typo "11 Fed" + "2025" -> "11 Feb 2025", "1,A00.00" -> 1400.0
        _box(134, 755, 204, 779, "11 Fed", 0.81),
        _box(258, 755, 540, 779, "11 Fcd ATM WDL-ATM 6707", 0.79),
        _box(888, 755, 974, 779, "1,A00.00", 0.93),
        _box(1218, 755, 1308, 779, "12,694.00", 0.92),
        _box(151, 787, 203, 809, "2025", 0.90),
        _box(274, 787, 435, 809, "2025BIRATI IND-", 0.82),
    ]
    ocr_mock = {
        "pages": [{"page_number": 1, "detections": detections}],
        "raw_text": "\n".join(d["text"] for d in detections),
        "average_confidence": 0.88,
    }
    ext = extract_and_validate_document(
        "Bank Statement",
        ocr_mock["raw_text"],
        ocr_result=ocr_mock,
    )
    sb = ext.structured_data
    assert isinstance(sb, BankStatementData)
    assert sb.account_holder_name == "Mr. ARJUN VERMA"
    assert sb.bank_name == "State Bank of India"
    assert sb.account_number_masked == "XXXX1905"
    assert sb.statement_period == "1 Jan 2025 to 30 Jun 2025"
    # No explicit Closing Balance header -> uses chronologically final ledger Balance (NOT Opening Balance 26,066.00)
    assert sb.closing_balance == 12694.0

    assert len(ext.transactions) == 6
    assert ext.transactions[0].transaction_date == "2 Jan 2025"
    assert ext.transactions[0].debit_amount == 15000.0
    assert ext.transactions[0].credit_amount == 0.0
    assert ext.transactions[0].balance == 11066.0
    assert "315604" in (ext.transactions[0].description or "")

    assert ext.transactions[1].transaction_date == "4 Jan 2025"
    assert ext.transactions[1].debit_amount == 900.0
    assert ext.transactions[1].balance == 10166.0
    assert "DAKSHINESWAR" in (ext.transactions[1].description or "")

    assert ext.transactions[2].transaction_date == "12 Jan 2025"
    assert ext.transactions[2].debit_amount == 1400.0
    assert ext.transactions[2].balance == 7246.0
    assert "MANICKTALA" in (ext.transactions[2].description or "")

    assert ext.transactions[3].transaction_date == "31 Jan 2025"
    assert ext.transactions[3].debit_amount == 0.0
    assert ext.transactions[3].credit_amount == 26448.0
    assert ext.transactions[3].balance == 33694.0

    # Clipped day "Feb 2025" kept as separate row and marked Invalid instead of inventing "1 Feb 2025"
    assert ext.transactions[4].transaction_date == "Feb 2025"
    assert ext.transactions[4].debit_amount == 20000.0
    assert ext.transactions[4].balance == 13694.0
    assert ext.transactions[4].validation_status == "Invalid"

    assert ext.transactions[5].transaction_date == "11 Feb 2025"
    assert ext.transactions[5].debit_amount == 1400.0
    assert ext.transactions[5].balance == 12694.0
    assert "BIRATI IND-" in (ext.transactions[5].description or "")

    # Verify "Balance as on <start_date>" WITHOUT a transaction ledger NEVER populates closing_balance
    _, open_only_data, _, _ = extract_bank_statement(
        "State Bank of India\n"
        "Account Holder Name: Arjun Verma\n"
        "Account Statement from 1 Jan 2025 to 30 Jun 2025\n"
        "Balance as on 1 Jan 2025 : 26,066.00\n"
    )
    assert open_only_data.closing_balance is None

    # Verify "Balance as on <end_date>" DOES populate closing_balance when it matches period end date
    _, end_bal_data, _, _ = extract_bank_statement(
        "State Bank of India\n"
        "Account Holder Name: Arjun Verma\n"
        "Account Statement from 1 Jan 2025 to 30 Jun 2025\n"
        "Balance as on 30 Jun 2025 : 12,694.00\n"
    )
    assert end_bal_data.closing_balance == 12694.0

    # 2. Rendered SBI-style PNG table run end-to-end through EasyOCR
    img = Image.new("RGB", (1240, 700), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    h_font = _get_test_font(24)
    b_font = _get_test_font(18)

    draw.text((40, 28), "State Bank of India", fill=(0, 0, 0), font=h_font)
    draw.text((40, 78), "Account Name : Mr. Rohan Kulkarni", fill=(0, 0, 0), font=b_font)
    draw.text((40, 114), "Account Number : 00000041234567890", fill=(0, 0, 0), font=b_font)
    draw.text((40, 150), "Balance as on 01 Jan 2026 : 50,000.00", fill=(0, 0, 0), font=b_font)
    draw.text((40, 186), "Account Statement from 01 Jan 2026 to 30 Jun 2026", fill=(0, 0, 0), font=b_font)

    draw.line([(35, 232), (1200, 232)], fill=(0, 0, 0), width=2)
    draw.text((40, 245), "Txn Date", fill=(0, 0, 0), font=b_font)
    draw.text((195, 245), "Value Date", fill=(0, 0, 0), font=b_font)
    draw.text((345, 245), "Description", fill=(0, 0, 0), font=b_font)
    draw.text((645, 245), "Ref No./Cheque No.", fill=(0, 0, 0), font=b_font)
    draw.text((870, 245), "Debit", fill=(0, 0, 0), font=b_font)
    draw.text((1000, 245), "Credit", fill=(0, 0, 0), font=b_font)
    draw.text((1115, 245), "Balance", fill=(0, 0, 0), font=b_font)

    draw.text((40, 295), "5 Jan 2026", fill=(0, 0, 0), font=b_font)
    draw.text((195, 295), "5 Jan 2026", fill=(0, 0, 0), font=b_font)
    draw.text((345, 295), "TO CLEARING", fill=(0, 0, 0), font=b_font)
    draw.text((645, 295), "315604", fill=(0, 0, 0), font=b_font)
    draw.text((855, 295), "12,000.00", fill=(0, 0, 0), font=b_font)
    draw.text((1105, 295), "38,000.00", fill=(0, 0, 0), font=b_font)

    draw.text((40, 345), "31 Jan 2026", fill=(0, 0, 0), font=b_font)
    draw.text((195, 345), "31 Jan 2026", fill=(0, 0, 0), font=b_font)
    draw.text((345, 345), "SALARY CREDIT", fill=(0, 0, 0), font=b_font)
    draw.text((985, 345), "42,000.00", fill=(0, 0, 0), font=b_font)
    draw.text((1105, 345), "80,000.00", fill=(0, 0, 0), font=b_font)

    sbi_img = tmp_path / "sbi_style_stmt.png"
    img.save(sbi_img)

    ocr_sbi = run_ocr_on_document(sbi_img)
    cls_sbi = classify_document(ocr_sbi.raw_text, ocr_sbi.average_confidence)
    assert cls_sbi.predicted_type == "Bank Statement"
    sbi_ext = extract_and_validate_document(cls_sbi.effective_type, ocr_sbi.raw_text, ocr_result=ocr_sbi)
    assert sbi_ext.structured_data.account_holder_name == "Mr. Rohan Kulkarni"
    assert sbi_ext.structured_data.account_number_masked == "XXXX7890"
    assert sbi_ext.structured_data.statement_period == "01 Jan 2026 to 30 Jun 2026"
    assert sbi_ext.structured_data.closing_balance == 80000.0
    assert len(sbi_ext.transactions) == 2
    assert sbi_ext.transactions[0].debit_amount == 12000.0
    assert sbi_ext.transactions[0].credit_amount == 0.0
    assert sbi_ext.transactions[0].balance == 38000.0
    assert sbi_ext.transactions[1].debit_amount == 0.0
    assert sbi_ext.transactions[1].credit_amount == 42000.0
    assert sbi_ext.transactions[1].balance == 80000.0
