"""Automatic Loan Application prefilling and currency-preserving calculations."""

from datetime import date
from typing import Any

from modules.document_processing import (
    PaymentFrequency,
    mask_pan_number,
)
from modules.document_processing.schemas import parse_flexible_date

FREQUENCY_MULTIPLIERS: dict[PaymentFrequency, int] = {
    "monthly": 12,
    "biweekly": 26,
    "weekly": 52,
    "annual": 1,
}

SUPPORTED_HOME_OWNERSHIP: tuple[str, ...] = ("RENT", "OWN", "MORTGAGE", "OTHER")
SUPPORTED_LOAN_INTENTS: tuple[str, ...] = (
    "EDUCATION",
    "MEDICAL",
    "PERSONAL",
    "VENTURE",
    "DEBTCONSOLIDATION",
    "HOMEIMPROVEMENT",
)


def calculate_age_from_dob(
    dob_str: str | None,
    reference_date: date | None = None,
) -> int:
    """Compute exact completed years of age from a verified date of birth."""
    if not dob_str or not str(dob_str).strip():
        raise ValueError("Verified PAN Card date of birth is required to calculate age.")

    dob = parse_flexible_date(str(dob_str).strip())
    if dob is None:
        raise ValueError(f"Invalid verified date of birth '{dob_str}'.")

    today = reference_date or date.today()
    if dob > today:
        raise ValueError(f"Date of birth '{dob_str}' cannot be in the future.")

    age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
    if age < 18 or age > 110:
        raise ValueError(
            f"Derived applicant age ({age}) must be between 18 and 110 years."
        )
    return age


def compute_annual_income(
    net_salary: float | None,
    payment_frequency: str | None,
    currency: str | None = None,
) -> dict[str, Any]:
    """Derive annual income strictly when both payment frequency and currency are confirmed."""
    if net_salary is None or net_salary <= 0:
        raise ValueError("Verified positive net salary is required to compute annual income.")

    if not payment_frequency or payment_frequency not in FREQUENCY_MULTIPLIERS:
        raise ValueError(
            "Confirmed payment frequency (monthly, biweekly, weekly, or annual) is required "
            "before converting salary into annual income."
        )

    if not currency or not str(currency).strip():
        raise ValueError(
            "Confirmed salary currency is required before calculating annual income."
        )

    freq: PaymentFrequency = payment_frequency  # type: ignore[assignment]
    multiplier = FREQUENCY_MULTIPLIERS[freq]
    annual_income = round(float(net_salary) * multiplier, 2)
    resolved_currency = str(currency).strip().upper()
    return {
        "base_salary": round(float(net_salary), 2),
        "payment_frequency": freq,
        "multiplier": multiplier,
        "annual_income": annual_income,
        "currency": resolved_currency,
    }


def compute_loan_to_income_ratio(loan_amnt: float, annual_income: float) -> float:
    """Compute loan_to_income_ratio (loan_amnt / annual_income), distinct from conventional DTI."""
    if loan_amnt <= 0:
        raise ValueError("Requested loan amount must be greater than zero.")
    if annual_income <= 0:
        raise ValueError("Verified annual income must be greater than zero.")
    return round(float(loan_amnt) / float(annual_income), 4)


def compute_balance_coverage_ratio(
    closing_balance: float | None,
    loan_amnt: float,
) -> float | None:
    """Compute verified bank closing balance coverage relative to requested loan amount."""
    if closing_balance is None or loan_amnt <= 0:
        return None
    return round(float(closing_balance) / float(loan_amnt), 4)


def build_prefilled_application_data(
    salary_data: dict[str, Any],
    bank_data: dict[str, Any],
    pan_data: dict[str, Any],
    reference_date: date | None = None,
) -> dict[str, Any]:
    """Assemble prefilled INR loan application fields solely from verified documents."""
    applicant_name = (pan_data.get("name") or "").strip()
    if not applicant_name:
        raise ValueError("Verified PAN Card full name is missing.")

    dob_str = pan_data.get("date_of_birth")
    age = calculate_age_from_dob(dob_str, reference_date=reference_date)

    income_info = compute_annual_income(
        net_salary=salary_data.get("net_salary"),
        payment_frequency=salary_data.get("payment_frequency"),
        currency=salary_data.get("currency"),
    )

    employer_name = (salary_data.get("employer_name") or "").strip()
    if not employer_name:
        raise ValueError("Verified Salary Slip employer name is missing.")

    closing_balance = bank_data.get("closing_balance")
    if closing_balance is None:
        raise ValueError("Verified Bank Statement closing balance is missing.")

    raw_pan = pan_data.get("pan_number")
    pan_masked = pan_data.get("pan_number_masked") or mask_pan_number(raw_pan)

    return {
        "applicant_name": applicant_name,
        "pan_number_masked": pan_masked,
        "date_of_birth": str(dob_str).strip(),
        "age": age,
        "base_net_salary": income_info["base_salary"],
        "payment_frequency": income_info["payment_frequency"],
        "income_multiplier": income_info["multiplier"],
        "annual_income": income_info["annual_income"],
        "currency": income_info["currency"],
        "employer_name": employer_name,
        "employee_id": salary_data.get("employee_id"),
        "pay_period": salary_data.get("pay_period"),
        "bank_name": bank_data.get("bank_name"),
        "account_number_masked": bank_data.get("account_number_masked"),
        "statement_period": bank_data.get("statement_period"),
        "closing_balance": round(float(closing_balance), 2),
        "bank_currency": bank_data.get("currency") or income_info["currency"],
    }
