"""Document-level data validation for structured extraction outputs."""

from datetime import date, datetime
import re
from typing import Any

from pydantic import ValidationError

from .information_extractor import (
    BANK_STATEMENT_FIELDS,
    PAN_FIELDS,
    SALARY_SLIP_FIELDS,
    _detect_currency_token,
    _normalize_payment_frequency_token,
    extract_document_fields,
    mask_account_number,
)
from .ocr_engine import OCRDocumentResult
from .schemas import (
    CURRENCY_ALIASES,
    PAN_REGEX,
    PAYMENT_FREQUENCY_ALIASES,
    BankStatementData,
    BankTransaction,
    DocumentClassificationResult,
    DocumentType,
    ExtractedField,
    ExtractionResult,
    PANCardData,
    SalarySlipData,
    ValidationIssue,
    ValidationStatus,
    ValidationSummary,
    parse_flexible_date,
)

LOW_FIELD_OCR_CONFIDENCE = 0.65
LOW_DOC_OCR_CONFIDENCE = 0.60

REQUIRED_FIELDS: dict[DocumentType, set[str]] = {
    "Salary Slip": {"employee_name", "employer_name", "net_salary", "pay_period"},
    "Bank Statement": {
        "account_holder_name",
        "bank_name",
        "account_number_masked",
        "statement_period",
        "closing_balance",
    },
    "PAN Card": {"name", "pan_number"},
    "Unknown Document": set(),
}

WORKFLOW_REQUIRED_FIELDS: dict[DocumentType, set[str]] = {
    "Salary Slip": {
        "employee_name",
        "employer_name",
        "net_salary",
        "payment_frequency",
        "currency",
    },
    "Bank Statement": {
        "account_holder_name",
        "bank_name",
        "account_number_masked",
        "statement_period",
        "closing_balance",
    },
    "PAN Card": {"name", "pan_number", "date_of_birth"},
    "Unknown Document": set(),
}

NUMERIC_FIELDS: dict[DocumentType, set[str]] = {
    "Salary Slip": {"basic_salary", "gross_salary", "net_salary", "deductions"},
    "Bank Statement": {"opening_balance", "closing_balance"},
    "PAN Card": set(),
    "Unknown Document": set(),
}

PAY_PERIOD_RE = re.compile(
    r"(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s*[-/]?\s*\d{4}|\b\d{1,2}[-/]\d{4}\b|\b\d{4}[-/]\d{1,2}\b)",
    re.IGNORECASE,
)

PERIOD_SPLIT_RE = re.compile(r"\b(?:to|t0)\b|\s+-\s+|\s+–\s+", re.IGNORECASE)


def _severity_rank(status: ValidationStatus) -> int:
    return {"Valid": 0, "Needs Review": 1, "Invalid": 2}[status]


def _escalate_status(current: ValidationStatus, target: ValidationStatus) -> ValidationStatus:
    return target if _severity_rank(target) > _severity_rank(current) else current


def _add_issue(
    issues: list[ValidationIssue],
    field: ExtractedField | None,
    field_name: str,
    severity: ValidationStatus,
    code: str,
    message: str,
) -> None:
    issues.append(
        ValidationIssue(
            field_name=field_name,
            severity=severity,
            code=code,
            message=message,
        )
    )
    if field is not None:
        field.validation_status = _escalate_status(field.validation_status, severity)
        if field.validation_message:
            if message not in field.validation_message:
                field.validation_message = f"{field.validation_message} | {message}"
        else:
            field.validation_message = message


def _parse_statement_period(period_text: str) -> tuple[date | None, date | None]:
    """Extract start and end dates from a bank statement period string."""
    parts = [p.strip() for p in PERIOD_SPLIT_RE.split(period_text) if p.strip()]
    if len(parts) == 2:
        return parse_flexible_date(parts[0]), parse_flexible_date(parts[1])

    # Fallback: search for two date matches inside the string.
    date_matches = re.findall(
        r"\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b",
        period_text,
    )
    if len(date_matches) >= 2:
        return parse_flexible_date(date_matches[0]), parse_flexible_date(date_matches[1])
    return None, None


def _coerce_numeric_input(value: Any) -> tuple[float | Any | None, bool]:
    if value is None or value == "":
        return None, True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value), True
    cleaned = re.sub(r"(?:rs\.?|inr|₹|,|/-|\s)", "", str(value), flags=re.IGNORECASE)
    if re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
        return float(cleaned), True
    return value, False


def _validate_salary_slip(
    fields: dict[str, ExtractedField],
    issues: list[ValidationIssue],
) -> tuple[SalarySlipData, list[str]]:
    schema_errors: list[str] = []
    numeric_keys = NUMERIC_FIELDS["Salary Slip"]

    for name, field in fields.items():
        if name in numeric_keys and field.value is not None:
            parsed, is_num = _coerce_numeric_input(field.value)
            field.value = parsed
            if not is_num:
                _add_issue(
                    issues,
                    field,
                    name,
                    "Invalid",
                    "invalid_numeric_amount",
                    f"Field '{name}' has non-numeric value '{parsed}'.",
                )
            elif isinstance(parsed, float) and parsed < 0:
                _add_issue(
                    issues,
                    field,
                    name,
                    "Invalid",
                    "negative_salary_value",
                    f"Field '{name}' cannot be negative ({parsed}).",
                )

    pay_period_field = fields.get("pay_period")
    if pay_period_field and pay_period_field.value is not None:
        if not PAY_PERIOD_RE.search(str(pay_period_field.value)):
            _add_issue(
                issues,
                pay_period_field,
                "pay_period",
                "Needs Review",
                "invalid_pay_period",
                f"Pay period '{pay_period_field.value}' could not be parsed as a month/year.",
            )

    freq_field = fields.get("payment_frequency")
    if freq_field and freq_field.value is not None:
        raw_freq = " ".join(str(freq_field.value).strip().lower().split())
        norm_freq = PAYMENT_FREQUENCY_ALIASES.get(raw_freq) or _normalize_payment_frequency_token(raw_freq)
        if norm_freq:
            freq_field.value = norm_freq
        else:
            _add_issue(
                issues,
                freq_field,
                "payment_frequency",
                "Invalid",
                "invalid_payment_frequency",
                f"Payment frequency '{freq_field.value}' must be monthly, biweekly, weekly, or annual.",
            )

    currency_field = fields.get("currency")
    if currency_field and currency_field.value is not None:
        raw_cur = " ".join(str(currency_field.value).strip().lower().split())
        norm_cur = CURRENCY_ALIASES.get(raw_cur) or _detect_currency_token(raw_cur) or raw_cur.upper()
        if norm_cur in {"INR", "USD", "EUR", "GBP"}:
            currency_field.value = norm_cur
        else:
            _add_issue(
                issues,
                currency_field,
                "currency",
                "Invalid",
                "unrecognized_currency",
                f"Currency '{currency_field.value}' is unsupported. Confirm a valid currency (e.g. INR).",
            )

    # Cross-field salary sanity checks (flag for review, never auto-reject/fraud).
    basic = fields["basic_salary"].value if "basic_salary" in fields else None
    gross = fields["gross_salary"].value if "gross_salary" in fields else None
    net = fields["net_salary"].value if "net_salary" in fields else None
    deductions = fields["deductions"].value if "deductions" in fields else None

    if isinstance(gross, float) and isinstance(net, float) and gross >= 0 and net >= 0:
        if gross < net:
            _add_issue(
                issues,
                fields["gross_salary"],
                "gross_salary",
                "Needs Review",
                "salary_inconsistency",
                f"Gross salary ({gross}) is lower than net salary ({net}).",
            )
        if isinstance(deductions, float) and deductions >= 0:
            expected_net = gross - deductions
            if abs(expected_net - net) > 1.0:
                _add_issue(
                    issues,
                    fields["net_salary"],
                    "net_salary",
                    "Needs Review",
                    "salary_math_mismatch",
                    f"Gross ({gross}) minus deductions ({deductions}) does not match net ({net}).",
                )

    if isinstance(basic, float) and isinstance(gross, float) and basic >= 0 and gross >= 0:
        if basic > gross:
            _add_issue(
                issues,
                fields["basic_salary"],
                "basic_salary",
                "Needs Review",
                "salary_inconsistency",
                f"Basic salary ({basic}) exceeds gross salary ({gross}).",
            )

    clean_kwargs: dict[str, Any] = {}
    for key in SALARY_SLIP_FIELDS:
        val = fields[key].value if key in fields else None
        if key in numeric_keys:
            clean_kwargs[key] = val if isinstance(val, (int, float)) and val >= 0 else None
        elif key == "payment_frequency":
            clean_kwargs[key] = val if val in {"monthly", "biweekly", "weekly", "annual"} else None
        else:
            clean_kwargs[key] = str(val) if val is not None else None

    try:
        structured = SalarySlipData(**clean_kwargs)
    except ValidationError as exc:
        schema_errors.append(str(exc))
        structured = SalarySlipData.model_construct(**clean_kwargs)

    return structured, schema_errors


def _validate_bank_statement(
    fields: dict[str, ExtractedField],
    transactions: list[BankTransaction],
    issues: list[ValidationIssue],
) -> tuple[BankStatementData, list[str]]:
    schema_errors: list[str] = []

    for bal_key in ("opening_balance", "closing_balance"):
        bal_field = fields.get(bal_key)
        if bal_field and bal_field.value is not None:
            parsed, is_num = _coerce_numeric_input(bal_field.value)
            bal_field.value = parsed
            if not is_num:
                _add_issue(
                    issues,
                    bal_field,
                    bal_key,
                    "Invalid",
                    "invalid_numeric_amount",
                    f"Balance field '{bal_key}' value '{parsed}' is not a valid number.",
                )

    acct_field = fields.get("account_number_masked")
    if acct_field and acct_field.value is not None:
        acct_field.value = mask_account_number(str(acct_field.value))

    start_field = fields.get("statement_start_date")
    end_field = fields.get("statement_end_date")
    period_field = fields.get("statement_period")

    # If user supplied/corrected start & end dates manually without editing statement_period, sync it.
    if (
        (not period_field or period_field.value is None)
        and start_field
        and start_field.value is not None
        and end_field
        and end_field.value is not None
    ):
        if period_field is not None:
            period_field.value = f"{start_field.value} to {end_field.value}"
            period_field.extraction_status = "extracted"
            period_field.validation_status = "Valid"
            period_field.validation_message = None

    period_start: date | None = None
    period_end: date | None = None
    if period_field and period_field.value is not None:
        period_start, period_end = _parse_statement_period(str(period_field.value))
        if period_start is None or period_end is None:
            _add_issue(
                issues,
                period_field,
                "statement_period",
                "Needs Review",
                "invalid_statement_period",
                f"Statement period '{period_field.value}' could not be parsed into start and end dates.",
            )
        elif period_end < period_start:
            _add_issue(
                issues,
                period_field,
                "statement_period",
                "Invalid",
                "inconsistent_statement_period",
                f"Statement period end date ({period_end}) precedes start date ({period_start}).",
            )

    parsed_start_explicit: date | None = None
    parsed_end_explicit: date | None = None
    if start_field and start_field.value is not None:
        parsed_start_explicit = parse_flexible_date(str(start_field.value))
        if parsed_start_explicit is None:
            _add_issue(
                issues,
                start_field,
                "statement_start_date",
                "Invalid",
                "invalid_date",
                f"Statement start date '{start_field.value}' is not a valid calendar date.",
            )
    if end_field and end_field.value is not None:
        parsed_end_explicit = parse_flexible_date(str(end_field.value))
        if parsed_end_explicit is None:
            _add_issue(
                issues,
                end_field,
                "statement_end_date",
                "Invalid",
                "invalid_date",
                f"Statement end date '{end_field.value}' is not a valid calendar date.",
            )
    if (
        parsed_start_explicit is not None
        and parsed_end_explicit is not None
        and parsed_end_explicit < parsed_start_explicit
    ):
        _add_issue(
            issues,
            end_field,
            "statement_end_date",
            "Invalid",
            "inconsistent_statement_period",
            f"Statement end date ({parsed_end_explicit}) precedes start date ({parsed_start_explicit}).",
        )

    bank_cur_field = fields.get("currency")
    if bank_cur_field and bank_cur_field.value is not None:
        raw_cur = " ".join(str(bank_cur_field.value).strip().lower().split())
        norm_cur = CURRENCY_ALIASES.get(raw_cur) or _detect_currency_token(raw_cur) or raw_cur.upper()
        bank_cur_field.value = norm_cur

    valid_txns: list[BankTransaction] = []
    for idx, txn in enumerate(transactions, start=1):
        txn_status: ValidationStatus = txn.validation_status
        txn_msgs: list[str] = [txn.validation_message] if txn.validation_message else []

        parsed_txn_date: date | None = None
        if not txn.transaction_date:
            txn_status = _escalate_status(txn_status, "Invalid")
            txn_msgs.append("Missing transaction date.")
        else:
            parsed_txn_date = parse_flexible_date(txn.transaction_date)
            if parsed_txn_date is None:
                txn_status = _escalate_status(txn_status, "Invalid")
                txn_msgs.append(f"Invalid transaction date '{txn.transaction_date}'.")
            elif period_start and period_end and period_end >= period_start:
                if not (period_start <= parsed_txn_date <= period_end):
                    txn_status = _escalate_status(txn_status, "Needs Review")
                    txn_msgs.append(
                        f"Transaction date {parsed_txn_date} falls outside statement period."
                    )

        if not txn.description:
            txn_status = _escalate_status(txn_status, "Needs Review")
            txn_msgs.append("Missing transaction description.")

        if txn.debit_amount is not None and txn.debit_amount < 0:
            txn_status = _escalate_status(txn_status, "Invalid")
            txn_msgs.append("Negative debit amount.")

        if txn.credit_amount is not None and txn.credit_amount < 0:
            txn_status = _escalate_status(txn_status, "Invalid")
            txn_msgs.append("Negative credit amount.")

        if (
            txn.debit_amount is not None
            and txn.credit_amount is not None
            and txn.debit_amount > 0
            and txn.credit_amount > 0
        ):
            txn_status = _escalate_status(txn_status, "Needs Review")
            txn_msgs.append("Both debit and credit are positive in the same transaction.")

        if txn.debit_amount is None and txn.credit_amount is None:
            txn_status = _escalate_status(txn_status, "Invalid")
            txn_msgs.append("Transaction missing both debit and credit amounts.")

        if txn.ocr_confidence is not None and txn.ocr_confidence < LOW_FIELD_OCR_CONFIDENCE:
            txn_status = _escalate_status(txn_status, "Needs Review")
            txn_msgs.append(
                f"Low OCR confidence ({round(txn.ocr_confidence * 100, 1)}%)."
            )

        txn.validation_status = txn_status
        txn.validation_message = " | ".join(dict.fromkeys(txn_msgs)) if txn_msgs else None

        if txn_status == "Invalid":
            _add_issue(
                issues,
                None,
                f"transaction_{idx}",
                "Invalid",
                "invalid_transaction_record",
                f"Transaction #{idx}: {txn.validation_message}",
            )
        elif txn_status == "Needs Review":
            _add_issue(
                issues,
                None,
                f"transaction_{idx}",
                "Needs Review",
                "transaction_needs_review",
                f"Transaction #{idx}: {txn.validation_message}",
            )

        if txn_status != "Invalid":
            try:
                valid_txns.append(BankTransaction.model_validate(txn.model_dump()))
            except ValidationError as exc:
                schema_errors.append(str(exc))

    opening_field = fields.get("opening_balance")
    closing_field = fields.get("closing_balance")
    clean_opening = (
        float(opening_field.value)
        if opening_field and isinstance(opening_field.value, (int, float))
        else None
    )
    clean_closing = (
        float(closing_field.value)
        if closing_field and isinstance(closing_field.value, (int, float))
        else None
    )
    clean_start = (
        str(start_field.value)
        if start_field
        and start_field.value is not None
        and parse_flexible_date(str(start_field.value)) is not None
        else None
    )
    clean_end = (
        str(end_field.value)
        if end_field
        and end_field.value is not None
        and parse_flexible_date(str(end_field.value)) is not None
        else None
    )
    clean_kwargs = {
        "account_holder_name": (
            str(fields["account_holder_name"].value)
            if "account_holder_name" in fields and fields["account_holder_name"].value is not None
            else None
        ),
        "bank_name": (
            str(fields["bank_name"].value)
            if "bank_name" in fields and fields["bank_name"].value is not None
            else None
        ),
        "account_number_masked": (
            str(fields["account_number_masked"].value)
            if "account_number_masked" in fields and fields["account_number_masked"].value is not None
            else None
        ),
        "statement_period": (
            str(fields["statement_period"].value)
            if "statement_period" in fields and fields["statement_period"].value is not None
            else None
        ),
        "statement_start_date": clean_start,
        "statement_end_date": clean_end,
        "opening_balance": clean_opening,
        "closing_balance": clean_closing,
        "currency": (
            str(fields["currency"].value)
            if "currency" in fields and fields["currency"].value is not None
            else None
        ),
        "transactions": valid_txns,
    }

    try:
        structured = BankStatementData(**clean_kwargs)
    except ValidationError as exc:
        schema_errors.append(str(exc))
        structured = BankStatementData.model_construct(**clean_kwargs)

    return structured, schema_errors


def _validate_pan_card(
    fields: dict[str, ExtractedField],
    issues: list[ValidationIssue],
) -> tuple[PANCardData, list[str]]:
    schema_errors: list[str] = []

    pan_field = fields.get("pan_number")
    valid_pan: str | None = None
    if pan_field and pan_field.value is not None:
        normalized_pan = str(pan_field.value).strip().upper().replace(" ", "")
        pan_field.value = normalized_pan
        if not PAN_REGEX.match(normalized_pan):
            _add_issue(
                issues,
                pan_field,
                "pan_number",
                "Invalid",
                "invalid_pan_format",
                f"PAN '{normalized_pan}' does not match format AAAAA9999A.",
            )
        else:
            valid_pan = normalized_pan

    dob_field = fields.get("date_of_birth")
    valid_dob: str | None = None
    if dob_field and dob_field.value is not None:
        dob_text = str(dob_field.value).strip()
        parsed_dob = parse_flexible_date(dob_text)
        if parsed_dob is None:
            _add_issue(
                issues,
                dob_field,
                "date_of_birth",
                "Invalid",
                "invalid_date",
                f"Date of birth '{dob_text}' is not a valid calendar date.",
            )
        elif parsed_dob > date.today():
            _add_issue(
                issues,
                dob_field,
                "date_of_birth",
                "Invalid",
                "future_date",
                f"Date of birth '{dob_text}' cannot be in the future.",
            )
        else:
            age_years = (date.today() - parsed_dob).days / 365.25
            if age_years < 18 or age_years > 110:
                _add_issue(
                    issues,
                    dob_field,
                    "date_of_birth",
                    "Needs Review",
                    "unusual_age",
                    f"Derived applicant age ({int(age_years)}) is outside typical 18-110 range.",
                )
            valid_dob = dob_text

    name_val = (
        str(fields["name"].value)
        if "name" in fields and fields["name"].value is not None
        else None
    )
    clean_kwargs = {
        "name": name_val,
        "pan_number": valid_pan,
        "date_of_birth": valid_dob,
    }
    try:
        structured = PANCardData(**clean_kwargs)
    except ValidationError as exc:
        schema_errors.append(str(exc))
        structured = PANCardData.model_construct(**clean_kwargs)

    return structured, schema_errors


def validate_extraction(
    document_type: DocumentType,
    fields: dict[str, ExtractedField],
    transactions: list[BankTransaction] | None = None,
    conflicts: list[str] | None = None,
    ocr_average_confidence: float | None = None,
    document_id: str | None = None,
    manually_edited: bool = False,
) -> ExtractionResult:
    """Run all Phase 2.4 validation checks on extracted fields and return ExtractionResult."""
    issues: list[ValidationIssue] = []
    txns = list(transactions or [])
    conflict_list = list(conflicts or [])

    if document_type == "Unknown Document":
        _add_issue(
            issues,
            None,
            "document_type",
            "Needs Review",
            "unknown_document_type",
            "Document type is Unknown. Please select the correct document type manually.",
        )

    if (
        ocr_average_confidence is not None
        and ocr_average_confidence < LOW_DOC_OCR_CONFIDENCE
        and not manually_edited
    ):
        _add_issue(
            issues,
            None,
            "ocr_overall",
            "Needs Review",
            "low_ocr_confidence",
            f"Overall OCR confidence is low ({round(ocr_average_confidence * 100, 1)}%); manual review required.",
        )

    for conflict_msg in conflict_list:
        _add_issue(
            issues,
            None,
            "conflicts",
            "Needs Review",
            "duplicate_or_conflicting_field",
            conflict_msg,
        )

    required_set = REQUIRED_FIELDS.get(document_type, set())
    for field_name, field in fields.items():
        if field.value is None or field.value == "":
            field.extraction_status = "missing"
            if field_name in required_set:
                _add_issue(
                    issues,
                    field,
                    field_name,
                    "Needs Review",
                    "missing_required_field",
                    f"Required field '{field_name}' is missing.",
                )
            else:
                field.validation_status = "Needs Review"
                field.validation_message = "Optional field not present in document."
            continue

        if field.extraction_status == "ambiguous":
            _add_issue(
                issues,
                field,
                field_name,
                "Needs Review",
                "duplicate_or_conflicting_field",
                f"Multiple conflicting values found for '{field_name}'; please verify.",
            )

        if (
            field.ocr_confidence is not None
            and field.ocr_confidence < LOW_FIELD_OCR_CONFIDENCE
            and not manually_edited
        ):
            _add_issue(
                issues,
                field,
                field_name,
                "Needs Review",
                "low_ocr_confidence",
                f"Low OCR confidence ({round(field.ocr_confidence * 100, 1)}%) on source line.",
            )

    schema_errors: list[str] = []
    if document_type == "Salary Slip":
        structured_data, schema_errors = _validate_salary_slip(fields, issues)
    elif document_type == "Bank Statement":
        structured_data, schema_errors = _validate_bank_statement(fields, txns, issues)
    elif document_type == "PAN Card":
        structured_data, schema_errors = _validate_pan_card(fields, issues)
    else:
        structured_data = {}

    valid_count = sum(1 for f in fields.values() if f.validation_status == "Valid")
    needs_review_count = sum(1 for f in fields.values() if f.validation_status == "Needs Review")
    invalid_count = sum(1 for f in fields.values() if f.validation_status == "Invalid")

    has_invalid = invalid_count > 0 or any(i.severity == "Invalid" for i in issues)
    has_review = needs_review_count > 0 or any(i.severity == "Needs Review" for i in issues)
    if has_invalid:
        overall_status: ValidationStatus = "Invalid"
    elif has_review or not fields:
        overall_status = "Needs Review"
    else:
        overall_status = "Valid"

    summary = ValidationSummary(
        overall_status=overall_status,
        valid_count=valid_count,
        needs_review_count=needs_review_count,
        invalid_count=invalid_count,
        issues=issues,
        manual_review_recommended=(overall_status != "Valid"),
    )

    return ExtractionResult(
        document_id=document_id,
        document_type=document_type,
        structured_data=structured_data,
        fields=fields,
        transactions=txns,
        validation_summary=summary,
        conflicts=conflict_list,
        manually_edited=manually_edited,
        schema_errors=schema_errors,
    )


def extract_and_validate_document(
    document_type: DocumentType,
    raw_text: str,
    ocr_result: OCRDocumentResult | dict[str, Any] | None = None,
    document_id: str | None = None,
) -> ExtractionResult:
    """Run Stage 1 Regex extraction followed by Phase 2.4 document validation."""
    fields, _, txns, conflicts = extract_document_fields(
        document_type=document_type,
        raw_text=raw_text,
        ocr_result=ocr_result,
    )
    avg_conf: float | None = None
    if isinstance(ocr_result, dict):
        avg_conf = ocr_result.get("average_confidence")
    elif ocr_result is not None:
        avg_conf = ocr_result.average_confidence

    return validate_extraction(
        document_type=document_type,
        fields=fields,
        transactions=txns,
        conflicts=conflicts,
        ocr_average_confidence=avg_conf,
        document_id=document_id,
        manually_edited=False,
    )


def revalidate_manual_edits(
    document_type: DocumentType,
    edited_fields: dict[str, Any],
    transactions: list[dict[str, Any]] | None = None,
    previous_fields: dict[str, dict[str, Any]] | None = None,
    ocr_average_confidence: float | None = None,
    document_id: str | None = None,
) -> ExtractionResult:
    """Apply user-edited field values, preserve source OCR info, and re-run validation."""
    expected_keys = {
        "Salary Slip": SALARY_SLIP_FIELDS,
        "Bank Statement": BANK_STATEMENT_FIELDS,
        "PAN Card": PAN_FIELDS,
    }.get(document_type, ())

    rebuilt_fields: dict[str, ExtractedField] = {}
    prev_map = previous_fields or {}
    for key in expected_keys:
        raw_val = edited_fields.get(key)
        if isinstance(raw_val, str):
            raw_val = raw_val.strip()
            if raw_val == "":
                raw_val = None
        if key == "account_number_masked" and raw_val is not None:
            raw_val = mask_account_number(str(raw_val))

        prev_meta = prev_map.get(key, {})
        rebuilt_fields[key] = ExtractedField(
            value=raw_val,
            source_text=prev_meta.get("source_text"),
            ocr_confidence=prev_meta.get("ocr_confidence"),
            extraction_status="missing" if raw_val is None else "extracted",
            validation_status="Valid" if raw_val is not None else "Needs Review",
        )

    rebuilt_txns: list[BankTransaction] = []
    for raw_txn in transactions or []:
        debit_val, debit_ok = _coerce_numeric_input(raw_txn.get("debit_amount"))
        credit_val, credit_ok = _coerce_numeric_input(raw_txn.get("credit_amount"))
        bal_val, bal_ok = _coerce_numeric_input(raw_txn.get("balance"))
        txn_status: ValidationStatus = "Valid"
        txn_msg: str | None = None
        if not (debit_ok and credit_ok and bal_ok):
            txn_status = "Invalid"
            txn_msg = "Invalid numeric amount in transaction row."

        rebuilt_txns.append(
            BankTransaction.model_construct(
                transaction_date=raw_txn.get("transaction_date"),
                description=raw_txn.get("description"),
                debit_amount=debit_val if isinstance(debit_val, float) else None,
                credit_amount=credit_val if isinstance(credit_val, float) else None,
                balance=bal_val if isinstance(bal_val, float) else None,
                source_text=raw_txn.get("source_text"),
                ocr_confidence=raw_txn.get("ocr_confidence"),
                validation_status=txn_status,
                validation_message=txn_msg,
            )
        )

    return validate_extraction(
        document_type=document_type,
        fields=rebuilt_fields,
        transactions=rebuilt_txns,
        conflicts=[],
        ocr_average_confidence=ocr_average_confidence,
        document_id=document_id,
        manually_edited=True,
    )


def evaluate_workflow_step_readiness(
    expected_type: DocumentType,
    classification: DocumentClassificationResult,
    extraction: ExtractionResult,
) -> dict[str, Any]:
    """Evaluate strict step-level verification readiness without blocking on missing optional fields."""
    req_set = WORKFLOW_REQUIRED_FIELDS.get(expected_type, set())
    classification_matches = classification.effective_type == expected_type

    field_states: dict[str, dict[str, Any]] = {}
    missing_required: list[str] = []
    invalid_fields: list[str] = []
    review_fields: list[str] = []

    for field_name, meta in extraction.fields.items():
        is_required = field_name in req_set
        is_missing = meta.value is None or meta.value == "" or meta.extraction_status == "missing"

        if meta.validation_status == "Invalid":
            display_status = "Invalid"
            invalid_fields.append(field_name)
        elif is_missing:
            display_status = "Missing"
            if is_required:
                missing_required.append(field_name)
        elif meta.validation_status == "Needs Review":
            display_status = "Needs Review"
            if is_required:
                review_fields.append(field_name)
            elif meta.validation_message and "Low OCR confidence" not in meta.validation_message:
                review_fields.append(field_name)
        else:
            display_status = "Valid"

        # Enforce positive net salary for Salary Slip verification in loan workflow.
        if (
            expected_type == "Salary Slip"
            and field_name == "net_salary"
            and not is_missing
            and isinstance(meta.value, (int, float))
            and meta.value <= 0
        ):
            display_status = "Invalid"
            if field_name not in invalid_fields:
                invalid_fields.append(field_name)

        field_states[field_name] = {
            "display_status": display_status,
            "required": is_required,
            "message": (
                "Net salary must be greater than zero."
                if (
                    expected_type == "Salary Slip"
                    and field_name == "net_salary"
                    and display_status == "Invalid"
                    and isinstance(meta.value, (int, float))
                    and meta.value <= 0
                )
                else (
                    "Optional field not present."
                    if (is_missing and not is_required)
                    else (
                        f"Required field '{field_name}' is missing."
                        if (
                            is_missing
                            and is_required
                            and (
                                not meta.validation_message
                                or meta.validation_message == "Optional field not present in document."
                            )
                        )
                        else meta.validation_message
                    )
                )
            ),
        }

    # Ensure every workflow-required key is accounted for even if omitted from extraction.fields.
    for req_key in req_set:
        if req_key not in field_states:
            missing_required.append(req_key)
            field_states[req_key] = {
                "display_status": "Missing",
                "required": True,
                "message": f"Required field '{req_key}' is missing.",
            }

    doc_level_issues = [
        issue
        for issue in extraction.validation_summary.issues
        if issue.field_name in {"ocr_overall", "conflicts", "document_type"}
        and not extraction.manually_edited
    ]

    can_save = (
        classification_matches
        and not missing_required
        and not invalid_fields
        and not review_fields
        and not extraction.schema_errors
        and not doc_level_issues
    )

    if not classification_matches:
        overall_message = (
            f"Uploaded document was classified as '{classification.effective_type}' "
            f"instead of '{expected_type}'. Upload a valid {expected_type} or correct the document type."
        )
    elif can_save:
        overall_message = f"{expected_type} Verified Successfully"
    else:
        problems: list[str] = []
        if missing_required:
            problems.append("missing required field(s): " + ", ".join(missing_required))
        if invalid_fields:
            problems.append("invalid field(s): " + ", ".join(invalid_fields))
        if review_fields:
            problems.append("field(s) needing review: " + ", ".join(review_fields))
        if doc_level_issues:
            problems.append("; ".join(i.message for i in doc_level_issues))
        overall_message = "Verification incomplete — please correct/confirm " + "; ".join(problems) + "."

    return {
        "can_save": can_save,
        "classification_matches": classification_matches,
        "overall_message": overall_message,
        "missing_required_fields": missing_required,
        "invalid_fields": invalid_fields,
        "review_fields": review_fields,
        "field_states": field_states,
    }
