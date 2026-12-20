"""Pydantic schemas for document classification, structured extraction, and validation."""

from datetime import date, datetime
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

DocumentType = Literal[
    "Salary Slip",
    "Bank Statement",
    "PAN Card",
    "Unknown Document",
]
MatchStrength = Literal["Strong", "Moderate", "Weak", "None"]
ExtractionStatus = Literal["extracted", "missing", "ambiguous"]
ValidationStatus = Literal["Valid", "Needs Review", "Invalid"]
PaymentFrequency = Literal["monthly", "biweekly", "weekly", "annual"]

PAYMENT_FREQUENCY_ALIASES: dict[str, PaymentFrequency] = {
    "monthly": "monthly",
    "month": "monthly",
    "per month": "monthly",
    "pm": "monthly",
    "p.m.": "monthly",
    "biweekly": "biweekly",
    "bi-weekly": "biweekly",
    "fortnightly": "biweekly",
    "weekly": "weekly",
    "week": "weekly",
    "per week": "weekly",
    "annual": "annual",
    "annually": "annual",
    "yearly": "annual",
    "per annum": "annual",
    "pa": "annual",
    "p.a.": "annual",
}

CURRENCY_ALIASES: dict[str, str] = {
    "inr": "INR",
    "rs": "INR",
    "rs.": "INR",
    "₹": "INR",
    "rupees": "INR",
    "usd": "USD",
    "$": "USD",
    "eur": "EUR",
    "€": "EUR",
    "gbp": "GBP",
    "£": "GBP",
}

PAN_REGEX = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
DATE_FORMATS = (
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%Y-%m-%d",
    "%d/%m/%y",
    "%d-%m-%y",
    "%d %b %Y",
    "%d %B %Y",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%d-%b-%y",
    "%d %b %y",
)


def parse_flexible_date(raw_value: str) -> date | None:
    """Parse common financial document date formats into a calendar date."""
    normalized = re.sub(r"\s*([/-])\s*", r"\1", raw_value.replace(",", " ").strip())
    cleaned = " ".join(normalized.split())
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


class ExtractedField(BaseModel):
    """Per-field extraction metadata including source OCR line and validation status."""

    value: Any | None = None
    source_text: str | None = None
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    extraction_status: ExtractionStatus = "missing"
    validation_status: ValidationStatus = "Needs Review"
    validation_message: str | None = None


class ValidationIssue(BaseModel):
    """Single validation finding attached to a document or extracted field."""

    field_name: str
    severity: ValidationStatus
    code: str
    message: str


class ValidationSummary(BaseModel):
    """Aggregated document-level validation report."""

    overall_status: ValidationStatus
    valid_count: int = 0
    needs_review_count: int = 0
    invalid_count: int = 0
    issues: list[ValidationIssue] = Field(default_factory=list)
    manual_review_recommended: bool = True
    note: str = (
        "Validation distinguishes missing, low-confidence, and invalid values for human "
        "review and never classifies an applicant or document as fraudulent."
    )


class DocumentClassificationResult(BaseModel):
    """Rule-based classification output with keyword/pattern evidence."""

    predicted_type: DocumentType
    effective_type: DocumentType
    rule_match_score: float = Field(ge=0.0, le=1.0)
    match_strength: MatchStrength
    matched_keywords: list[str] = Field(default_factory=list)
    matched_patterns: list[str] = Field(default_factory=list)
    candidate_scores: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    manual_confirmation_required: bool = True
    manually_corrected: bool = False
    disclaimer: str = (
        "Rule-match score reflects keyword/pattern evidence only, not a calibrated probability."
    )


class SalarySlipData(BaseModel):
    """Structured schema for Salary Slip documents (optional fields remain nullable)."""

    document_type: Literal["salary_slip"] = "salary_slip"
    employee_name: str | None = None
    employer_name: str | None = None
    employee_id: str | None = None
    pay_period: str | None = None
    basic_salary: float | None = None
    gross_salary: float | None = None
    net_salary: float | None = None
    deductions: float | None = None
    payment_frequency: PaymentFrequency | None = None
    currency: str | None = None

    @field_validator("employee_name", "employer_name", "employee_id", "pay_period", mode="before")
    @classmethod
    def _clean_optional_text(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = " ".join(str(value).strip().split())
        return text or None

    @field_validator("payment_frequency", mode="before")
    @classmethod
    def _normalize_payment_frequency(cls, value: Any) -> PaymentFrequency | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).strip().lower().split())
        if not cleaned:
            return None
        if cleaned in PAYMENT_FREQUENCY_ALIASES:
            return PAYMENT_FREQUENCY_ALIASES[cleaned]
        raise ValueError(
            f"Unsupported payment frequency '{value}'. "
            "Expected one of: monthly, biweekly, weekly, annual."
        )

    @field_validator("currency", mode="before")
    @classmethod
    def _normalize_currency(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).strip().lower().split())
        if not cleaned:
            return None
        return CURRENCY_ALIASES.get(cleaned, cleaned.upper())

    @field_validator("basic_salary", "gross_salary", "net_salary", "deductions")
    @classmethod
    def _validate_non_negative_amount(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if value < 0:
            raise ValueError("Salary and deduction amounts cannot be negative.")
        if value > 100_000_000:
            raise ValueError("Amount exceeds reasonable salary limit.")
        return round(float(value), 2)


class BankTransaction(BaseModel):
    """Single parsed transaction row inside a bank statement."""

    transaction_date: str | None = None
    description: str | None = None
    debit_amount: float | None = None
    credit_amount: float | None = None
    balance: float | None = None
    source_text: str | None = None
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    validation_status: ValidationStatus = "Valid"
    validation_message: str | None = None

    @field_validator("transaction_date")
    @classmethod
    def _validate_transaction_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if parse_flexible_date(cleaned) is None:
            raise ValueError(f"Invalid transaction date format: '{value}'")
        return cleaned

    @field_validator("debit_amount", "credit_amount")
    @classmethod
    def _validate_non_negative_txn_amount(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if value < 0:
            raise ValueError("Transaction debit or credit amount cannot be negative.")
        return round(float(value), 2)

    @field_validator("balance")
    @classmethod
    def _round_balance(cls, value: float | None) -> float | None:
        return round(float(value), 2) if value is not None else None


class BankStatementData(BaseModel):
    """Structured schema for Bank Statement documents."""

    document_type: Literal["bank_statement"] = "bank_statement"
    account_holder_name: str | None = None
    bank_name: str | None = None
    account_number_masked: str | None = None
    statement_period: str | None = None
    statement_start_date: str | None = None
    statement_end_date: str | None = None
    opening_balance: float | None = None
    closing_balance: float | None = None
    currency: str | None = None
    transactions: list[BankTransaction] = Field(default_factory=list)

    @field_validator(
        "account_holder_name",
        "bank_name",
        "account_number_masked",
        "statement_period",
        mode="before",
    )
    @classmethod
    def _clean_optional_text(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = " ".join(str(value).strip().split())
        return text or None

    @field_validator("statement_start_date", "statement_end_date", mode="before")
    @classmethod
    def _validate_statement_date(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).strip().split())
        if not cleaned:
            return None
        if parse_flexible_date(cleaned) is None:
            raise ValueError(f"Invalid statement date '{value}'.")
        return cleaned

    @field_validator("currency", mode="before")
    @classmethod
    def _normalize_bank_currency(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(str(value).strip().lower().split())
        if not cleaned:
            return None
        return CURRENCY_ALIASES.get(cleaned, cleaned.upper())

    @field_validator("opening_balance", "closing_balance")
    @classmethod
    def _round_balances(cls, value: float | None) -> float | None:
        return round(float(value), 2) if value is not None else None


class PANCardData(BaseModel):
    """Structured schema for PAN Card documents."""

    document_type: Literal["pan_card"] = "pan_card"
    name: str | None = None
    pan_number: str | None = None
    date_of_birth: str | None = None

    @field_validator("name", mode="before")
    @classmethod
    def _clean_name(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = " ".join(str(value).strip().split())
        return text or None

    @field_validator("pan_number", mode="before")
    @classmethod
    def _validate_pan(cls, value: Any) -> str | None:
        if value is None:
            return None
        normalized = str(value).strip().upper().replace(" ", "")
        if not normalized:
            return None
        if not PAN_REGEX.match(normalized):
            raise ValueError(
                f"Invalid PAN format '{value}'. Expected 5 letters, 4 digits, 1 letter."
            )
        return normalized

    @field_validator("date_of_birth", mode="before")
    @classmethod
    def _validate_dob(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        if not cleaned:
            return None
        parsed = parse_flexible_date(cleaned)
        if parsed is None:
            raise ValueError(f"Invalid date of birth '{value}'.")
        if parsed > date.today():
            raise ValueError(f"Date of birth '{value}' cannot be in the future.")
        return cleaned


class ExtractionResult(BaseModel):
    """Complete structured extraction and validation output for one uploaded document."""

    document_id: str | None = None
    document_type: DocumentType
    structured_data: SalarySlipData | BankStatementData | PANCardData | dict[str, Any]
    fields: dict[str, ExtractedField] = Field(default_factory=dict)
    transactions: list[BankTransaction] = Field(default_factory=list)
    validation_summary: ValidationSummary
    conflicts: list[str] = Field(default_factory=list)
    manually_edited: bool = False
    schema_errors: list[str] = Field(default_factory=list)

