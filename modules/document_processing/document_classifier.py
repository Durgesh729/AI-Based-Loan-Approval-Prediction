"""Rule-based document classifier using OCR keyword and regex pattern evidence."""

import re

from .schemas import DocumentClassificationResult, DocumentType, MatchStrength

DOCUMENT_TYPES: tuple[DocumentType, ...] = (
    "Salary Slip",
    "Bank Statement",
    "PAN Card",
    "Unknown Document",
)

# Weighted keyword phrases per supported document type.
KEYWORD_RULES: dict[str, list[tuple[str, float]]] = {
    "Salary Slip": [
        ("salary slip", 3.5),
        ("payslip", 3.5),
        ("pay slip", 3.5),
        ("salary statement", 3.0),
        ("net monthly salary", 2.5),
        ("net salary", 2.0),
        ("net pay", 2.0),
        ("gross salary", 2.0),
        ("gross earnings", 2.0),
        ("gross earning", 2.0),
        ("total earnings", 1.8),
        ("total deductions", 1.8),
        ("basic salary", 2.0),
        ("basic pay", 2.0),
        ("house rent allowance", 1.5),
        ("special allowance", 1.5),
        ("allowances", 1.2),
        ("deductions", 1.2),
        ("employee id", 1.5),
        ("employee name", 1.2),
        ("pay period", 1.5),
        ("provident fund", 1.5),
        ("total ctc", 1.5),
        ("employer", 1.2),
    ],
    "Bank Statement": [
        ("bank statement", 3.5),
        ("account statement", 3.5),
        ("statement of account", 3.5),
        ("statement period", 2.5),
        ("opening balance", 2.5),
        ("closing balance", 2.5),
        ("available balance", 2.0),
        ("running balance", 2.0),
        ("account holder", 2.0),
        ("account number", 1.8),
        ("ifsc", 2.0),
        ("micr", 1.5),
        ("debit", 1.2),
        ("credit", 1.2),
        ("withdrawal", 1.4),
        ("withdrawals", 1.4),
        ("deposit", 1.4),
        ("deposits", 1.4),
        ("particulars", 1.2),
        ("narration", 1.2),
        ("transaction", 1.2),
        ("finbank", 1.5),
    ],
    "PAN Card": [
        ("income tax department", 4.0),
        ("permanent account number", 4.0),
        ("govt. of india", 2.5),
        ("government of india", 2.5),
        ("father's name", 1.5),
        ("fathers name", 1.5),
        ("date of birth", 1.2),
    ],
}

PATTERN_RULES: dict[str, list[tuple[str, re.Pattern[str], float]]] = {
    "Salary Slip": [
        (
            "salary_amount_line",
            re.compile(r"\b(net|gross|basic)\s+(monthly\s+)?(salary|pay|earnings)\s*[:;\-]?\s*(rs\.?|inr|₹)?\s*\d", re.IGNORECASE),
            2.0,
        ),
        (
            "emp_id_code",
            re.compile(r"\b(emp|employee)\s*(id|code|no)\b", re.IGNORECASE),
            1.5,
        ),
    ],
    "Bank Statement": [
        (
            "txn_date_row",
            re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b"),
            1.2,
        ),
        (
            "masked_or_acct_digits",
            re.compile(r"\b(x{2,}|\*{2,})[\s\-x\*]*\d{3,4}\b", re.IGNORECASE),
            1.5,
        ),
        (
            "bank_title_suffix",
            re.compile(r"\b[a-z]+\s+fin?bank\b", re.IGNORECASE),
            1.5,
        ),
    ],
    "PAN Card": [
        (
            "pan_number_format",
            re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
            4.0,
        ),
    ],
}

# Reference score used to normalize rule-match evidence onto [0.0, 1.0].
REFERENCE_CEILING = {
    "Salary Slip": 12.0,
    "Bank Statement": 12.0,
    "PAN Card": 10.0,
}

MIN_SCORE_THRESHOLD = 3.0
AMBIGUITY_MARGIN = 2.0


def _score_to_strength(score: float, doc_type: DocumentType) -> tuple[float, MatchStrength]:
    """Compute a normalized rule-evidence ratio and human-readable strength tier."""
    if doc_type == "Unknown Document" or score <= 0:
        return 0.0, "None"

    ceiling = REFERENCE_CEILING.get(doc_type, 10.0)
    normalized = round(min(1.0, score / ceiling), 4)
    if score >= 6.5:
        return normalized, "Strong"
    if score >= 3.5:
        return normalized, "Moderate"
    return normalized, "Weak"


def classify_document(
    raw_text: str,
    ocr_average_confidence: float | None = None,
) -> DocumentClassificationResult:
    """Classify OCR text into Salary Slip, Bank Statement, PAN Card, or Unknown Document."""
    cleaned = (raw_text or "").strip()
    warnings: list[str] = []

    if len(cleaned) < 12:
        warnings.append("Insufficient OCR text available for reliable document classification.")
        return DocumentClassificationResult(
            predicted_type="Unknown Document",
            effective_type="Unknown Document",
            rule_match_score=0.0,
            match_strength="None",
            matched_keywords=[],
            matched_patterns=[],
            candidate_scores={
                "Salary Slip": 0.0,
                "Bank Statement": 0.0,
                "PAN Card": 0.0,
            },
            warnings=warnings,
            manual_confirmation_required=True,
        )

    lowered = cleaned.lower()
    scores: dict[str, float] = {}
    keywords_by_type: dict[str, list[str]] = {}
    patterns_by_type: dict[str, list[str]] = {}

    for doc_type in ("Salary Slip", "Bank Statement", "PAN Card"):
        total_score = 0.0
        matched_kw: list[str] = []
        matched_pat: list[str] = []

        for keyword, weight in KEYWORD_RULES[doc_type]:
            if keyword in lowered:
                total_score += weight
                matched_kw.append(keyword)

        for pat_name, pattern, weight in PATTERN_RULES[doc_type]:
            # PAN format must match uppercase cleanly; other patterns use IGNORECASE.
            if pattern.search(cleaned):
                total_score += weight
                matched_pat.append(pat_name)

        scores[doc_type] = round(total_score, 2)
        keywords_by_type[doc_type] = matched_kw
        patterns_by_type[doc_type] = matched_pat

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_type_str, top_score = ranked[0]
    second_type_str, second_score = ranked[1]

    if top_score < MIN_SCORE_THRESHOLD:
        warnings.append(
            "No document type met minimum keyword/pattern evidence; classified as Unknown Document."
        )
        return DocumentClassificationResult(
            predicted_type="Unknown Document",
            effective_type="Unknown Document",
            rule_match_score=round(min(1.0, top_score / 10.0), 4),
            match_strength="Weak" if top_score > 0 else "None",
            matched_keywords=keywords_by_type[top_type_str],
            matched_patterns=patterns_by_type[top_type_str],
            candidate_scores=scores,
            warnings=warnings,
            manual_confirmation_required=True,
        )

    predicted_type: DocumentType = top_type_str  # type: ignore[assignment]
    rule_score, match_strength = _score_to_strength(top_score, predicted_type)
    manual_confirm = match_strength != "Strong"

    if second_score >= MIN_SCORE_THRESHOLD and (top_score - second_score) < AMBIGUITY_MARGIN:
        warnings.append(
            f"Close rule-match score between {top_type_str} ({top_score}) and "
            f"{second_type_str} ({second_score}). Please confirm document type manually."
        )
        manual_confirm = True

    if ocr_average_confidence is not None and ocr_average_confidence < 0.60:
        warnings.append(
            f"Low average OCR confidence ({round(ocr_average_confidence * 100, 1)}%); "
            "classification should be confirmed manually."
        )
        manual_confirm = True

    return DocumentClassificationResult(
        predicted_type=predicted_type,
        effective_type=predicted_type,
        rule_match_score=rule_score,
        match_strength=match_strength,
        matched_keywords=keywords_by_type[top_type_str],
        matched_patterns=patterns_by_type[top_type_str],
        candidate_scores=scores,
        warnings=warnings,
        manual_confirmation_required=manual_confirm,
    )


def apply_manual_classification_override(
    classification: DocumentClassificationResult,
    selected_type: DocumentType,
) -> DocumentClassificationResult:
    """Return an updated classification record reflecting a human-selected document type."""
    if selected_type not in DOCUMENT_TYPES:
        raise ValueError(f"Unsupported document type: {selected_type}")

    changed = selected_type != classification.predicted_type
    warnings = list(classification.warnings)
    if changed:
        warnings.append(
            f"Document type manually corrected from '{classification.predicted_type}' "
            f"to '{selected_type}'."
        )

    return classification.model_copy(
        update={
            "effective_type": selected_type,
            "manually_corrected": changed,
            "manual_confirmation_required": False,
            "warnings": list(dict.fromkeys(warnings)),
        }
    )
