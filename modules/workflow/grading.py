"""Project-defined backend risk grading module using evaluated scorecard thresholds.

This module computes an internal underwriting risk score (0-100) from four factors:
1. Loan-to-Income Ratio (loan_amnt / annual_income): 0-50 points
2. Employment Length (person_emp_length): 0-20 points
3. Bank Statement Balance Coverage (closing_balance / loan_amnt): 0-20 points
4. Credit History Length (cb_person_cred_hist_length): 0-10 points

The grade (A-G) is assigned first from the score using approved cutoffs (18, 32, 46, 58, 70, 82),
and the corresponding interest rate is assigned strictly post-grade (never used as an input).

Disclaimer: This is a project-defined risk assessment and does not represent an actual CIBIL/FICO
bureau credit score or replicate the upstream grading process of dataset/train.csv.
"""

from typing import Literal

from pydantic import BaseModel, Field

LoanGrade = Literal["A", "B", "C", "D", "E", "F", "G"]

APPROVED_GRADE_CUTOFFS: tuple[tuple[int, LoanGrade, str], ...] = (
    (18, "A", "Prime / Very Low Risk"),
    (32, "B", "Strong / Low Risk"),
    (46, "C", "Moderate Risk"),
    (58, "D", "Elevated Risk"),
    (70, "E", "High Risk"),
    (82, "F", "Very High Risk"),
    (100, "G", "Severe Risk"),
)

# Interest rates assigned strictly AFTER grade assignment (derived from dataset/train.csv grade medians).
GRADE_INTEREST_RATES: dict[LoanGrade, float] = {
    "A": 7.49,
    "B": 10.99,
    "C": 13.49,
    "D": 15.33,
    "E": 16.70,
    "F": 18.62,
    "G": 20.16,
}

RISK_GRADING_DISCLAIMER = (
    "Project-defined risk assessment calculated from loan-to-income ratio, employment length, "
    "credit history length, and verified bank statement balance coverage. This is not an actual "
    "CIBIL/FICO bureau credit grade and does not reproduce the original dataset's upstream grading."
)


class RiskFactorBreakdown(BaseModel):
    """Single-factor score contribution inside the risk grading breakdown."""

    factor: str
    label: str
    observed_value: str
    points: int
    max_points: int
    rule_matched: str


class RiskGradingResult(BaseModel):
    """Complete backend risk score, read-only loan grade, post-grade interest rate, and breakdown."""

    risk_score: int = Field(ge=0, le=100)
    max_score: int = 100
    loan_grade: LoanGrade
    risk_tier: str
    assigned_interest_rate: float
    loan_to_income_ratio: float
    balance_coverage_ratio: float
    breakdown: list[RiskFactorBreakdown]
    methodology: str = "project_defined_4_factor_scorecard_v1"
    disclaimer: str = RISK_GRADING_DISCLAIMER


def _score_loan_to_income_ratio(lti: float) -> tuple[int, str]:
    if lti <= 0.10:
        return 0, "loan_to_income_ratio <= 0.10 (0 / 50 pts)"
    if lti <= 0.20:
        return 10, "0.10 < loan_to_income_ratio <= 0.20 (10 / 50 pts)"
    if lti <= 0.30:
        return 20, "0.20 < loan_to_income_ratio <= 0.30 (20 / 50 pts)"
    if lti <= 0.40:
        return 38, "0.30 < loan_to_income_ratio <= 0.40 (38 / 50 pts)"
    return 50, "loan_to_income_ratio > 0.40 (50 / 50 pts)"


def _score_employment_length(emp_years: float) -> tuple[int, str]:
    if emp_years >= 10.0:
        return 0, "Employment >= 10.0 years (0 / 20 pts)"
    if emp_years >= 5.0:
        return 4, "5.0 <= Employment < 10.0 years (4 / 20 pts)"
    if emp_years >= 2.0:
        return 10, "2.0 <= Employment < 5.0 years (10 / 20 pts)"
    return 20, "Employment < 2.0 years (20 / 20 pts)"


def _score_balance_coverage(closing_balance: float, loan_amnt: float) -> tuple[int, float, str]:
    coverage = round(float(closing_balance) / float(loan_amnt), 4)
    if closing_balance <= 0 or coverage < 0.02:
        return 20, coverage, "Coverage < 0.02 or non-positive balance (20 / 20 pts)"
    if coverage < 0.10:
        return 15, coverage, "0.02 <= Coverage < 0.10 (15 / 20 pts)"
    if coverage < 0.25:
        return 10, coverage, "0.10 <= Coverage < 0.25 (10 / 20 pts)"
    if coverage < 0.50:
        return 5, coverage, "0.25 <= Coverage < 0.50 (5 / 20 pts)"
    return 0, coverage, "Coverage >= 0.50 of requested loan (0 / 20 pts)"


def _score_credit_history_length(cred_hist_years: int) -> tuple[int, str]:
    if cred_hist_years >= 7:
        return 0, "Credit history >= 7 years (0 / 10 pts)"
    if cred_hist_years >= 4:
        return 4, "4 <= Credit history < 7 years (4 / 10 pts)"
    return 10, "Credit history < 4 years (10 / 10 pts)"


def map_score_to_grade(score: int) -> tuple[LoanGrade, str]:
    """Map bounded 0-100 risk score to grade A-G using approved thresholds (18, 32, 46, 58, 70, 82)."""
    for upper_bound, grade, tier in APPROVED_GRADE_CUTOFFS:
        if score <= upper_bound:
            return grade, tier
    return "G", "Severe Risk"


def evaluate_risk_grade(
    *,
    loan_amnt: float,
    annual_income: float,
    closing_balance: float,
    person_emp_length: float,
    cb_person_cred_hist_length: int,
) -> RiskGradingResult:
    """Compute backend risk score, assign loan grade A-G, then assign post-grade interest rate."""
    if loan_amnt <= 0:
        raise ValueError("Requested loan amount must be greater than zero.")
    if annual_income <= 0:
        raise ValueError("Verified annual income must be greater than zero.")
    if person_emp_length < 0:
        raise ValueError("Employment length cannot be negative.")
    if cb_person_cred_hist_length < 0:
        raise ValueError("Credit history length cannot be negative.")

    lti = round(float(loan_amnt) / float(annual_income), 4)
    lti_pts, lti_rule = _score_loan_to_income_ratio(lti)
    emp_pts, emp_rule = _score_employment_length(float(person_emp_length))
    bal_pts, coverage, bal_rule = _score_balance_coverage(float(closing_balance), float(loan_amnt))
    hist_pts, hist_rule = _score_credit_history_length(int(cb_person_cred_hist_length))

    total_score = lti_pts + emp_pts + bal_pts + hist_pts
    # Determine grade first, then look up corresponding interest rate strictly post-grade.
    assigned_grade, risk_tier = map_score_to_grade(total_score)
    assigned_rate = GRADE_INTEREST_RATES[assigned_grade]

    breakdown = [
        RiskFactorBreakdown(
            factor="loan_to_income_ratio",
            label="Loan-to-Income Ratio (loan_amnt / annual_income)",
            observed_value=f"{lti:.4f} ({lti * 100:.1f}%)",
            points=lti_pts,
            max_points=50,
            rule_matched=lti_rule,
        ),
        RiskFactorBreakdown(
            factor="person_emp_length",
            label="Employment Length",
            observed_value=f"{float(person_emp_length):.1f} yrs",
            points=emp_pts,
            max_points=20,
            rule_matched=emp_rule,
        ),
        RiskFactorBreakdown(
            factor="bank_balance_coverage",
            label="Bank Balance Coverage (closing_balance / loan_amnt)",
            observed_value=f"{coverage:.4f} ({coverage * 100:.1f}%)",
            points=bal_pts,
            max_points=20,
            rule_matched=bal_rule,
        ),
        RiskFactorBreakdown(
            factor="cb_person_cred_hist_length",
            label="Credit History Length",
            observed_value=f"{int(cb_person_cred_hist_length)} yrs",
            points=hist_pts,
            max_points=10,
            rule_matched=hist_rule,
        ),
    ]

    return RiskGradingResult(
        risk_score=total_score,
        loan_grade=assigned_grade,
        risk_tier=risk_tier,
        assigned_interest_rate=assigned_rate,
        loan_to_income_ratio=lti,
        balance_coverage_ratio=coverage,
        breakdown=breakdown,
    )
