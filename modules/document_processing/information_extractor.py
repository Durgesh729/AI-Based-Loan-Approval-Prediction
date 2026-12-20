"""Advanced Stage 1 rule-based information extraction (layout-aware OCR rows, multi-column spans & Regex)."""

from dataclasses import dataclass
import re
from typing import Any

from .ocr_engine import OCRDocumentResult
from .schemas import (
    BankStatementData,
    BankTransaction,
    DocumentType,
    ExtractedField,
    PANCardData,
    SalarySlipData,
    parse_flexible_date,
)

AMOUNT_TOKEN_RE = re.compile(
    r"^(?:[-]|nil|-?(?:rs\.?|inr|₹)?\s*(?=.*\d)[\d,.oO]+(?:\s*(?:cr|dr))?)\s*[|\[\]]*$",
    re.IGNORECASE,
)
LEADING_DATE_RE = re.compile(
    r"^(?P<date>\d{1,2}\s*[-/]\s*\d{1,2}\s*[-/]\s*\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}|\d{1,2}-[A-Za-z]{3}-\d{2,4}|\d{4}-\d{1,2}-\d{1,2})\b"
)
PAN_EXACT_RE = re.compile(r"\b([A-Z]{5}\s*[0-9]{4}\s*[A-Z])\b")
DOB_CANDIDATE_RE = re.compile(
    r"\b(\d{1,2}\s*[-/]\s*\d{1,2}\s*[-/]\s*\d{4}|\d{4}\s*[-/]\s*\d{1,2}\s*[-/]\s*\d{1,2})\b"
)
MONTH_YEAR_RE = re.compile(
    r"\b((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s*[-/]?\s*\d{4})\b",
    re.IGNORECASE,
)

PAN_NOISE_LINES = {
    "income tax department",
    "govt of india",
    "govt. of india",
    "government of india",
    "permanent account number",
    "permanent account number card",
    "name",
    "narne",
    "fathers name",
    "father's name",
    "date of birth",
    "data of birth",
    "dob",
    "signature",
    "verified",
    "digitally signed",
}

BANK_NAME_HINTS = (
    "hdfc bank",
    "state bank of india",
    "icici bank",
    "axis bank",
    "kotak mahindra bank",
    "punjab national bank",
    "bank of baroda",
    "canara bank",
    "indusind bank",
    "yes bank",
    "idfc first bank",
    "union bank of india",
    "federal bank",
)


@dataclass(frozen=True)
class OCRToken:
    """Single OCR word/box detection positioned inside a visual row."""

    text: str
    confidence: float | None
    x_min: float = 0.0
    x_max: float = 0.0


@dataclass(frozen=True)
class OCRRow:
    """Reconstructed visual line combining OCR detections on the same horizontal band."""

    page_number: int
    text: str
    average_confidence: float | None
    tokens: tuple[OCRToken, ...]


def _extract_pages_from_ocr(ocr_result: OCRDocumentResult | dict[str, Any] | None) -> list[Any]:
    if ocr_result is None:
        return []
    if isinstance(ocr_result, dict):
        return list(ocr_result.get("pages") or [])
    return list(ocr_result.pages)


def _build_ocr_rows(
    raw_text: str,
    ocr_result: OCRDocumentResult | dict[str, Any] | None = None,
) -> list[OCRRow]:
    """Reconstruct visual rows using OCR bounding boxes when available, else splitlines."""
    pages = _extract_pages_from_ocr(ocr_result)
    rows: list[OCRRow] = []

    for page in pages:
        page_num = page["page_number"] if isinstance(page, dict) else page.page_number
        detections = page.get("detections", []) if isinstance(page, dict) else page.detections
        if not detections:
            continue

        positioned: list[tuple[float, float, float, float, str, float]] = []
        heights: list[float] = []
        for det in detections:
            text = det["text"] if isinstance(det, dict) else det.text
            conf = det["confidence"] if isinstance(det, dict) else det.confidence
            bbox = det["bbox"] if isinstance(det, dict) else det.bbox
            if not bbox or len(bbox) < 4:
                continue
            ys = [pt[1] for pt in bbox]
            xs = [pt[0] for pt in bbox]
            y_center = (min(ys) + max(ys)) / 2.0
            height = max(8.0, float(max(ys) - min(ys)))
            heights.append(height)
            positioned.append(
                (y_center, float(min(xs)), float(max(xs)), height, text.strip(), float(conf))
            )

        if not positioned:
            continue

        avg_h = sum(heights) / len(heights)
        y_tolerance = max(14.0, avg_h * 0.55)

        positioned.sort(key=lambda item: (item[0], item[1]))
        grouped: list[list[tuple[float, float, float, float, str, float]]] = []
        for item in positioned:
            if not grouped:
                grouped.append([item])
                continue
            current_band_y = sum(x[0] for x in grouped[-1]) / len(grouped[-1])
            if abs(item[0] - current_band_y) <= y_tolerance:
                grouped[-1].append(item)
            else:
                grouped.append([item])

        for band in grouped:
            band.sort(key=lambda item: item[1])
            row_text = " ".join(x[4] for x in band if x[4])
            confs = [x[5] for x in band]
            avg_conf = round(sum(confs) / len(confs), 4) if confs else None
            tokens = tuple(
                OCRToken(
                    text=x[4],
                    confidence=round(x[5], 4),
                    x_min=x[1],
                    x_max=x[2],
                )
                for x in band
                if x[4]
            )
            rows.append(
                OCRRow(
                    page_number=int(page_num),
                    text=row_text,
                    average_confidence=avg_conf,
                    tokens=tokens,
                )
            )

    if rows:
        return rows

    fallback_rows: list[OCRRow] = []
    for line in (raw_text or "").splitlines():
        cleaned = line.strip()
        if not cleaned or (cleaned.startswith("--- Page") and cleaned.endswith("---")):
            continue
        # Split multi-column whitespace-gapped plain text into tokens so column stoppers work cleanly.
        parts = [p.strip() for p in re.split(r"\s{2,}|\t+", cleaned) if p.strip()]
        if not parts:
            parts = [cleaned]
        tokens = tuple(OCRToken(text=part, confidence=None) for part in parts)
        fallback_rows.append(
            OCRRow(
                page_number=1,
                text=cleaned,
                average_confidence=None,
                tokens=tokens,
            )
        )
    return fallback_rows


def _parse_numeric_or_raw(raw_val: str) -> tuple[float | str | None, bool]:
    """Parse monetary amounts cleanly across standard, Indian comma, and common OCR punctuation quirks."""
    cleaned = raw_val.strip()
    if not cleaned:
        return None, True

    # Strip currency prefixes, Cr/Dr markers, '/-' suffixes, and leading/trailing punctuation/grid pipes.
    normalized = re.sub(r"(?:rs\.?|inr|₹|/-)", "", cleaned, flags=re.IGNORECASE)
    normalized = re.sub(r"\b(?:cr|dr)\b\.?$", "", normalized.strip(" |[]"), flags=re.IGNORECASE)
    normalized = normalized.strip(" :;|[]")
    if not normalized:
        return cleaned, False

    # Fix common OCR thousands quirks:
    # 1) "1,.800.00" -> "1,800.00"
    normalized = normalized.replace(",.", ",").replace(".,", ".")
    # 2) Fix OCR 'O'/'o' -> '0' and monetary 'A' -> '4' (e.g. "1,A00.00") when real digits exist
    if (
        re.search(r"[,.]\d{2,3}", normalized)
        and len(re.findall(r"\d", normalized)) >= 2
        and re.fullmatch(r"-?[\d,.oOA\s]+", normalized)
    ):
        normalized = re.sub(r"[oO]", "0", normalized)
        normalized = re.sub(r"(?<=[\d,])A(?=[\d,.])", "4", normalized)
    elif re.search(r"\d", normalized) and re.fullmatch(r"-?[\d,.oO\s]+", normalized):
        normalized = re.sub(r"[oO]", "0", normalized)
    normalized = re.sub(r"\.(\d)[oO]$", r".\g<1>0", normalized)
    normalized = re.sub(r"\.[oO]{2}$", ".00", normalized)
    # 3) "17 473.00" -> "17473.00"
    normalized = re.sub(r"(?<=\d)\s+(?=\d{3}\b)", "", normalized)
    # 4) "2,798,00" (comma before 2 trailing cents digits) -> "2,798.00"
    normalized = re.sub(r",(\d{2})$", r".\1", normalized)
    # 5) "15.673.00" or "1.26.000.00" (OCR misread thousands comma as dot before final .dd)
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{2,3})+\.\d{1,2}", normalized):
        last_dot = normalized.rfind(".")
        normalized = normalized[:last_dot].replace(".", "") + normalized[last_dot:]

    compact = normalized.replace(",", "").replace(" ", "")
    if re.fullmatch(r"-?\d+(?:\.\d+)?", compact):
        return float(compact), True

    return cleaned, False


def mask_account_number(raw_account: str | None) -> str | None:
    """Mask bank account numbers so only the last 4 digits remain visible."""
    if not raw_account:
        return None
    compact = re.sub(r"[\s\-]", "", raw_account.strip())
    if not compact:
        return None
    digits = re.findall(r"\d", compact)
    if len(digits) >= 4:
        return f"XXXX{''.join(digits[-4:])}"
    if len(compact) >= 4:
        return f"XXXX{compact[-4:]}"
    return "XXXX"


def mask_pan_number(raw_pan: str | None) -> str | None:
    """Mask PAN numbers so only the last 4 characters remain visible in UI summaries."""
    if not raw_pan:
        return None
    compact = re.sub(r"\s+", "", raw_pan.strip().upper())
    if not compact:
        return None
    if len(compact) >= 4:
        return f"{'X' * (len(compact) - 4)}{compact[-4:]}"
    return "XXXX"


def _detect_currency_token(text: str) -> str | None:
    """Identify an explicit currency marker from text without assuming a default."""
    if not text:
        return None
    if re.search(r"₹|\brs\.?\b|\binr\b", text, re.IGNORECASE):
        return "INR"
    if re.search(r"\$|\busd\b", text, re.IGNORECASE):
        return "USD"
    if re.search(r"€|\beur\b", text, re.IGNORECASE):
        return "EUR"
    if re.search(r"£|\bgbp\b", text, re.IGNORECASE):
        return "GBP"
    return None


def _normalize_payment_frequency_token(raw_val: str | None) -> str | None:
    """Normalize explicit payment frequency text to a canonical literal if identifiable."""
    if not raw_val:
        return None
    lowered = " ".join(raw_val.strip().lower().split())
    if re.search(r"\b(?:bi[\-\s]?weekly|fortnightly)\b", lowered):
        return "biweekly"
    if re.search(r"\b(?:weekly|per\s+week)\b", lowered):
        return "weekly"
    if re.search(r"\b(?:monthly|per\s+month|p\.?\s*m\.?)\b", lowered):
        return "monthly"
    if re.search(r"\b(?:annual(?:ly)?|yearly|per\s+annum|p\.?\s*a\.?)\b", lowered):
        return "annual"
    return None


def _make_field(
    value: Any | None,
    source_text: str | None = None,
    ocr_confidence: float | None = None,
    status: str | None = None,
) -> ExtractedField:
    if value is None or value == "":
        return ExtractedField(
            value=None,
            source_text=source_text,
            ocr_confidence=ocr_confidence,
            extraction_status="missing",
            validation_status="Needs Review",
        )
    return ExtractedField(
        value=value,
        source_text=source_text,
        ocr_confidence=ocr_confidence,
        extraction_status=status or "extracted",  # type: ignore[arg-type]
        validation_status="Valid",
    )


def _record_match(
    matches: dict[str, list[tuple[Any, str, float | None, bool]]],
    field_name: str,
    value: Any,
    source_text: str,
    confidence: float | None,
    is_numeric_valid: bool = True,
) -> None:
    matches.setdefault(field_name, []).append(
        (value, source_text, confidence, is_numeric_valid)
    )


def _resolve_field_matches(
    field_names: tuple[str, ...],
    matches: dict[str, list[tuple[Any, str, float | None, bool]]],
) -> tuple[dict[str, ExtractedField], list[str]]:
    fields: dict[str, ExtractedField] = {}
    conflicts: list[str] = []

    for name in field_names:
        candidates = matches.get(name, [])
        if not candidates:
            fields[name] = _make_field(None)
            continue

        # Filter out noisy low-confidence (< 0.45) duplicates when at least one credible candidate exists.
        credible = [c for c in candidates if c[2] is None or c[2] >= 0.45]
        pool = credible if credible else candidates

        distinct_vals: list[str] = []
        for val, _, _, _ in pool:
            key = str(val).strip().lower()
            if key not in distinct_vals:
                distinct_vals.append(key)

        chosen_val, chosen_src, chosen_conf, is_valid_num = pool[0]
        if len(distinct_vals) > 1:
            conflicts.append(
                f"Conflicting candidates detected for '{name}': "
                f"{', '.join(str(c[0]) for c in pool)}."
            )
            field = _make_field(
                chosen_val,
                source_text=chosen_src,
                ocr_confidence=chosen_conf,
                status="ambiguous",
            )
        else:
            field = _make_field(
                chosen_val,
                source_text=chosen_src,
                ocr_confidence=chosen_conf,
            )

        if not is_valid_num:
            field.validation_status = "Invalid"
            field.validation_message = f"Could not parse numeric value '{chosen_val}'."
        fields[name] = field

    return fields, conflicts


def _matches_stop_label(
    tokens: tuple[OCRToken, ...],
    start_idx: int,
    stop_label_re: re.Pattern[str],
) -> bool:
    """Check whether 1-, 2-, or 3-token phrases starting at start_idx match a stop label."""
    n = len(tokens)
    for span in (3, 2, 1):
        if start_idx + span > n:
            continue
        if span > 1 and any(
            tokens[k].x_max > 0 and tokens[k + 1].x_min - tokens[k].x_max > 70
            for k in range(start_idx, start_idx + span - 1)
        ):
            continue
        phrase = " ".join(t.text.strip() for t in tokens[start_idx : start_idx + span]).strip()
        if stop_label_re.match(phrase):
            return True
    return False


def _extract_label_value_from_tokens(
    row: OCRRow,
    label_specs: list[tuple[str, re.Pattern[str]]],
    stop_label_re: re.Pattern[str],
) -> list[tuple[str, str, str, float | None]]:
    """Extract (field_name, raw_value, source_text, confidence) across multi-column OCR tokens."""
    found: list[tuple[str, str, str, float | None]] = []
    tokens = row.tokens
    n = len(tokens)
    idx = 0

    while idx < n:
        matched_field: str | None = None
        inline_val = ""
        matched_span = 1
        matched_label_text = ""
        matched_label_conf: float | None = None

        # Check 3-, 2-, and 1-token phrases (longest first) so EasyOCR-split labels like
        # ["Net", "Pay"] or ["Account", "Holder", "Name"] match seamlessly.
        for span in (3, 2, 1):
            if idx + span > n:
                continue
            if span > 1 and any(":" in t.text or ";" in t.text for t in tokens[idx : idx + span - 1]):
                continue
            if span > 1 and any(
                tokens[k].x_max > 0 and tokens[k + 1].x_min - tokens[k].x_max > 70
                for k in range(idx, idx + span - 1)
            ):
                continue

            candidate_text = " ".join(
                t.text.strip() for t in tokens[idx : idx + span]
            ).strip()
            for field_name, pat in label_specs:
                m = pat.match(candidate_text)
                if m:
                    matched_field = field_name
                    matched_span = span
                    matched_label_text = candidate_text
                    confs = [
                        t.confidence
                        for t in tokens[idx : idx + span]
                        if t.confidence is not None
                    ]
                    matched_label_conf = (
                        round(sum(confs) / len(confs), 4) if confs else None
                    )
                    if m.lastindex:
                        for g_idx in range(1, m.lastindex + 1):
                            if m.group(g_idx):
                                inline_val = m.group(g_idx).strip(" :;|")
                                break
                    break
            if matched_field is not None:
                break

        if matched_field is None:
            idx += 1
            continue

        # Case 1: value appeared inside the matched token/phrase (e.g. "Net Salary: 45000")
        if inline_val:
            mid_stop_pat = stop_label_re.pattern
            if mid_stop_pat.startswith("^"):
                mid_stop_pat = r"\b" + mid_stop_pat[1:]
            mid_stop_re = re.compile(mid_stop_pat, re.IGNORECASE)
            stop_m = mid_stop_re.search(inline_val)
            if stop_m and stop_m.start() > 0:
                inline_val = inline_val[: stop_m.start()].strip(" :;|")
            if inline_val and not stop_label_re.match(inline_val):
                found.append((matched_field, inline_val, matched_label_text, matched_label_conf))
            idx += matched_span
            continue

        # Case 2: value sits in the immediately following token(s) to the right on the same row.
        val_parts: list[str] = []
        val_confs: list[float] = []
        j = idx + matched_span
        last_label_tok = tokens[idx + matched_span - 1]
        while j < n:
            next_tok = tokens[j]
            nt = next_tok.text.strip()
            if nt in {":", ";", "|", "-"}:
                j += 1
                continue
            if _matches_stop_label(tokens, j, stop_label_re):
                break
            if val_parts and last_label_tok.x_max > 0 and next_tok.x_min - tokens[j - 1].x_max > 180:
                break
            val_parts.append(nt)
            if next_tok.confidence is not None:
                val_confs.append(next_tok.confidence)
            if len(val_parts) >= 1 and re.search(r"\d", nt) and matched_field in {
                "employee_id",
                "basic_salary",
                "gross_salary",
                "net_salary",
                "deductions",
                "closing_balance",
            }:
                j += 1
                break
            j += 1

        if val_parts:
            combined_val = " ".join(val_parts).strip(" :;|")
            src = (
                f"{matched_label_text}: {combined_val}"
                if ":" not in matched_label_text
                else f"{matched_label_text} {combined_val}"
            )
            avg_c = round(sum(val_confs) / len(val_confs), 4) if val_confs else matched_label_conf
            found.append((matched_field, combined_val, src, avg_c))
            idx = j
        else:
            idx += matched_span

    return found


# =====================================================================
# SALARY SLIP EXTRACTION
# =====================================================================

SALARY_SLIP_FIELDS = (
    "employee_name",
    "employer_name",
    "employee_id",
    "pay_period",
    "basic_salary",
    "gross_salary",
    "net_salary",
    "deductions",
    "payment_frequency",
    "currency",
)

SALARY_STOP_RE = re.compile(
    r"^(?:employee\s*(?:n[a-z]{2,3}|id|code|no\.?)|emp\.?\s*(?:name|id|code|no\.?)|"
    r"father'?s?\s*name|faten|faner|c[co][dj]e|doj|d\.o\.j|pan|bank\s*a/?c|bank\s*nam|"
    r"branch|designation|esi|category|scale|pay\s*mode|pay\s*frequency|payment\s*frequency|"
    r"currency|gender|shift|uan|aadhar|aadhaar|"
    r"month\s*days|total\s*paid|weekly|lwp|net\s*paid|amount(?:\s*rs\.?)?|earning[s5]?|"
    r"basic(?:\s*(?:salary|pay))?|hra|pf|provident\s*fund|total\s*(?:earnings|deductions)|"
    r"gross\s*(?:salary|pay|earnings?)|net\s*(?:monthly\s*)?(?:salary|pay)|"
    r"monthly\s*net\s*salary|take\s*home|deductions|pay\s*period|salary\s*(?:period|month)|"
    r"period|employer(?:\s*name)?|company(?:\s*name)?|total\s*ctc|in\s*words)\b",
    re.IGNORECASE,
)

SALARY_TOKEN_LABELS: list[tuple[str, re.Pattern[str]]] = [
    ("employee_name", re.compile(r"^(?:employee\s*n[a-z]{2,3}|emp\.?\s*name|name\s*of\s*employee)(?:\s*[:;\-]\s*(.+))?$", re.IGNORECASE)),
    ("employer_name", re.compile(r"^(?:employer\s*name|employer\s*[:;\-]\s*(.+)|company(?:\s*name)?(?:\s*[:;\-]\s*(.+))?|organization(?:\s*[:;\-]\s*(.+))?)$", re.IGNORECASE)),
    ("employee_id", re.compile(r"^(?:employee\s*(?:id|code|no\.?)|emp\.?\s*(?:id|code|no\.?)|c[co][dj]e)(?:\s*[:;\-]\s*(.+))?$", re.IGNORECASE)),
    ("pay_period", re.compile(r"^(?:pay\s*period|salary\s*(?:period|month)|pay\s*month|period|for\s*the\s*month\s*of)(?:\s*[:;\-]\s*(.+))?$", re.IGNORECASE)),
    ("payment_frequency", re.compile(r"^(?:pay(?:ment)?\s*frequency|salary\s*frequency|pay\s*cycle)(?:\s*[:;\-]\s*(.+))?$", re.IGNORECASE)),
    ("currency", re.compile(r"^(?:currency|pay\s*currency)(?:\s*[:;\-]\s*(.+))?$", re.IGNORECASE)),
    ("basic_salary", re.compile(r"^(?:basic\s*(?:salary|pay)|basic)(?:\s*[:;\-]\s*(.+))?$", re.IGNORECASE)),
    ("gross_salary", re.compile(r"^(?:gross\s*(?:salary|pay|earnings?)|total\s*earnings)(?:\s*[:;\-]\s*(.+))?$", re.IGNORECASE)),
    ("net_salary", re.compile(r"^(?:net\s*(?:monthly\s*)?(?:salary|pay)|monthly\s*net\s*salary|take\s*home(?:\s*pay)?)(?:\s*[:;\-]\s*(.+))?$", re.IGNORECASE)),
    ("deductions", re.compile(r"^(?:total\s*deductions|deductions(?:\s*\([^)]*\))?)(?:\s*[:;\-]\s*(.+))?$", re.IGNORECASE)),
]


def extract_salary_slip(
    raw_text: str,
    ocr_result: OCRDocumentResult | dict[str, Any] | None = None,
) -> tuple[dict[str, ExtractedField], SalarySlipData, list[str]]:
    """Extract Salary Slip fields across single- or multi-column layouts using Regex & OCR tokens."""
    rows = _build_ocr_rows(raw_text, ocr_result)
    matches: dict[str, list[tuple[Any, str, float | None, bool]]] = {}

    numeric_fields = {"basic_salary", "gross_salary", "net_salary", "deductions"}

    for row in rows:
        # 1) Token-span extraction handles 2-column payslips & label-without-colon cells cleanly.
        extracted_pairs = _extract_label_value_from_tokens(
            row,
            SALARY_TOKEN_LABELS,
            SALARY_STOP_RE,
        )
        for field_name, raw_val, src_text, conf in extracted_pairs:
            if field_name in numeric_fields:
                parsed, is_num = _parse_numeric_or_raw(raw_val)
                if parsed is not None:
                    _record_match(matches, field_name, parsed, src_text, conf, is_numeric_valid=is_num)
            elif field_name == "employee_id":
                code_m = re.match(r"([A-Za-z0-9\-_/]+)", raw_val)
                if code_m:
                    _record_match(matches, field_name, code_m.group(1), src_text, conf)
            elif field_name == "payment_frequency":
                norm_freq = _normalize_payment_frequency_token(raw_val)
                _record_match(matches, field_name, norm_freq or raw_val, src_text, conf)
            elif field_name == "currency":
                norm_cur = _detect_currency_token(raw_val) or raw_val.strip().upper()
                _record_match(matches, field_name, norm_cur, src_text, conf)
            else:
                _record_match(matches, field_name, raw_val, src_text, conf)

        # 2) Plain-text inline fallback when multiple label: value pairs sit inside a single string.
        if len(row.tokens) == 1:
            line = row.text.strip()
            for field_name, pat in SALARY_TOKEN_LABELS:
                if field_name in matches:
                    continue
                # Handle "Pay Period November 2026" without colon inside a single plain text line.
                no_colon_pat = re.compile(
                    pat.pattern.replace(r"(?:\s*[:;\-]\s*(.+))?$", r"\s+(.+)$"),
                    re.IGNORECASE,
                )
                m_nc = no_colon_pat.match(line)
                if m_nc and m_nc.group(1).strip():
                    raw_val = m_nc.group(1).strip(" :;-")
                    stop_m = SALARY_STOP_RE.search(raw_val)
                    if stop_m and stop_m.start() > 0:
                        raw_val = raw_val[: stop_m.start()].strip()
                    if raw_val:
                        if field_name in numeric_fields:
                            parsed, is_num = _parse_numeric_or_raw(raw_val)
                            if parsed is not None:
                                _record_match(matches, field_name, parsed, line, row.average_confidence, is_numeric_valid=is_num)
                        else:
                            _record_match(matches, field_name, raw_val, line, row.average_confidence)

    # Header fallback for employer_name (e.g., "SAG INFOTECH PV LTD" or "ABC TECHNOLOGIES PVT LTD").
    if "employer_name" not in matches:
        for idx, row in enumerate(rows[:8]):
            line = row.text.strip()
            lowered = line.lower()
            if any(marker in lowered for marker in ("salary slip", "payslip", "pay slip")):
                cleaned_header = re.sub(
                    r"\s*[-|:]?\s*(salary\s*slip|payslip|pay\s*slip).*$",
                    "",
                    line,
                    flags=re.IGNORECASE,
                ).strip()
                if cleaned_header and len(cleaned_header) >= 3:
                    _record_match(matches, "employer_name", cleaned_header, line, row.average_confidence)
                    break
                if idx > 0 and ":" not in rows[0].text:
                    _record_match(
                        matches,
                        "employer_name",
                        rows[0].text.strip(),
                        rows[0].text.strip(),
                        rows[0].average_confidence,
                    )
                break
            if re.search(r"\b(pvt|pv\s*ltd|ltd|limited|technologies|infotech|solutions|corp|inc|llp|systems)\b", lowered):
                _record_match(matches, "employer_name", line, line, row.average_confidence)
                break

    # Fallback for pay_period when written in title like "SALARY SLIP - NOVEMBER 2026".
    if "pay_period" not in matches:
        for row in rows[:6]:
            if re.search(r"\b(doj|joining|birth)\b", row.text, re.IGNORECASE):
                continue
            m_period = MONTH_YEAR_RE.search(row.text)
            if m_period:
                _record_match(matches, "pay_period", m_period.group(1).strip(), row.text, row.average_confidence)
                break

    # Arithmetic sanity disambiguation for gross_salary when CTC/footer lines contain noisy duplicates.
    if len(matches.get("gross_salary", [])) > 1 and "net_salary" in matches:
        net_val = matches["net_salary"][0][0]
        ded_val = matches["deductions"][0][0] if "deductions" in matches else 0.0
        if isinstance(net_val, float) and isinstance(ded_val, float):
            exact_math = [
                c
                for c in matches["gross_salary"]
                if isinstance(c[0], float) and abs((c[0] - ded_val) - net_val) <= 1.0
            ]
            if exact_math:
                matches["gross_salary"] = exact_math

    # Fallback for explicit payment_frequency phrases on salary lines (never guess silently).
    if "payment_frequency" not in matches:
        for row in rows:
            line = row.text.strip()
            lowered = line.lower()
            if "ctc" in lowered or "employer's contribution" in lowered:
                continue
            if re.search(
                r"\b(?:net\s+monthly\s+(?:salary|pay)|monthly\s+net\s+(?:salary|pay)|"
                r"monthly\s+(?:salary|pay)|per\s+month|p\.?\s*m\.?)\b",
                lowered,
            ):
                _record_match(matches, "payment_frequency", "monthly", line, row.average_confidence)
                break
            if re.search(r"\b(?:bi[\-\s]?weekly|fortnightly)\b", lowered):
                _record_match(matches, "payment_frequency", "biweekly", line, row.average_confidence)
                break
            if re.search(r"\b(?:weekly\s+(?:salary|pay)|per\s+week)\b", lowered):
                _record_match(matches, "payment_frequency", "weekly", line, row.average_confidence)
                break
            if re.search(r"\b(?:annual\s+(?:salary|net|pay)|per\s+annum|yearly)\b", lowered):
                _record_match(matches, "payment_frequency", "annual", line, row.average_confidence)
                break

    # Fallback for explicit currency tokens (₹, Rs., INR, $, USD) without inventing defaults.
    if "currency" not in matches:
        for row in rows:
            detected_cur = _detect_currency_token(row.text)
            if detected_cur:
                _record_match(matches, "currency", detected_cur, row.text, row.average_confidence)
                break

    fields, conflicts = _resolve_field_matches(SALARY_SLIP_FIELDS, matches)

    schema_kwargs: dict[str, Any] = {}
    for key in SALARY_SLIP_FIELDS:
        val = fields[key].value
        if key in numeric_fields:
            if isinstance(val, (int, float)) and val >= 0:
                schema_kwargs[key] = float(val)
            else:
                schema_kwargs[key] = None
        else:
            schema_kwargs[key] = str(val) if val is not None else None

    try:
        structured = SalarySlipData(**schema_kwargs)
    except Exception:
        safe_kwargs = dict(schema_kwargs)
        if safe_kwargs.get("payment_frequency") not in {"monthly", "biweekly", "weekly", "annual"}:
            safe_kwargs["payment_frequency"] = None
        structured = SalarySlipData.model_construct(**safe_kwargs)
    return fields, structured, conflicts


# =====================================================================
# BANK STATEMENT EXTRACTION
# =====================================================================

BANK_STATEMENT_FIELDS = (
    "account_holder_name",
    "bank_name",
    "account_number_masked",
    "statement_period",
    "statement_start_date",
    "statement_end_date",
    "opening_balance",
    "closing_balance",
    "currency",
)

BANK_STOP_RE = re.compile(
    r"^(?:acc[o0]unt\s*(?:ho[l1]der|n[ae]m[ce]|nu[mn]b[a-z]{1,2}r|n[o0]\.?|description)|"
    r"customer\s*(?:n[ae]m[ce]|id)|ho[l1]der\s*n[ae]m[ce]|"
    r"a/?c\s*(?:n[o0]\.?|nu[mn]b[a-z]{1,2}r)|acc\.?\s*(?:n[o0]\.?|nu[mn]b[a-z]{1,2}r)|"
    r"ifsc|ifs\s*code|micr(?:\s*code)?|branch|cif(?:\s*no\.?)?|currency|"
    r"drawing\s*power|interest\s*rate|mod\s*balance|balance\s*as\s*(?:on|of)|"
    r"statement\s*(?:period|from|start\s*date|end\s*date)|period|"
    r"opening\s*bal(?:ance)?|closing\s*bal(?:ance)?|"
    r"ending\s*balance|available\s*balance|ledger\s*balance|bank\s*n[ae]m[ce]|"
    r"nominee|email|phone)\b",
    re.IGNORECASE,
)

BANK_TOKEN_LABELS: list[tuple[str, re.Pattern[str]]] = [
    ("account_holder_name", re.compile(r"^(?:acc[o0]unt\s*ho[l1]der(?:\s*n[ae]m[ce])?|customer\s*n[ae]m[ce]|ho[l1]der\s*n[ae]m[ce]|primary\s*ho[l1]der|acc[o0]unt\s*n[ae]m[ce])(?:\s*[:;\-]\s*(.*)?)?$", re.IGNORECASE)),
    ("bank_name", re.compile(r"^(?:bank\s*n[ae]m[ce])(?:\s*[:;\-]\s*(.*)?)?$", re.IGNORECASE)),
    ("account_number_masked", re.compile(r"^(?:acc[o0]unt\s*(?:nu[mn]b[a-z]{1,2}r|n[o0]\.?)|a/?c\s*(?:n[o0]\.?|nu[mn]b[a-z]{1,2}r)|acc\.?\s*(?:n[o0]\.?|nu[mn]b[a-z]{1,2}r))(?:\s*[:;\-]\s*(.*)?)?$", re.IGNORECASE)),
    ("statement_period", re.compile(r"^(?:statement\s*period|period|duration)(?:\s*[:;\-]\s*(.*)?)?$", re.IGNORECASE)),
    ("statement_start_date", re.compile(r"^(?:statement\s*start\s*date|start\s*date|from\s*date)(?:\s*[:;\-]\s*(.*)?)?$", re.IGNORECASE)),
    ("statement_end_date", re.compile(r"^(?:statement\s*end\s*date|end\s*date|to\s*date)(?:\s*[:;\-]\s*(.*)?)?$", re.IGNORECASE)),
    ("opening_balance", re.compile(r"^(?:opening\s*bal(?:ance)?|beginning\s*balance|initial\s*balance)(?:\s*[:;\-]\s*(.*)?)?$", re.IGNORECASE)),
    ("closing_balance", re.compile(r"^(?:closing\s*bal(?:ance)?|ending\s*balance|available\s*balance|ledger\s*balance)(?:\s*[:;\-]\s*(.*)?)?$", re.IGNORECASE)),
    ("currency", re.compile(r"^(?:currency)(?:\s*[:;\-]\s*(.*)?)?$", re.IGNORECASE)),
]

_OCR_MONTH_TYPOS: dict[str, str] = {
    "jau": "Jan",
    "jam": "Jan",
    "1an": "Jan",
    "fed": "Feb",
    "fcd": "Feb",
    "fcb": "Feb",
    "fe6": "Feb",
    "rnay": "May",
    "juu": "Jun",
    "jvn": "Jun",
    "jui": "Jul",
    "ang": "Aug",
    "scp": "Sep",
    "0ct": "Oct",
    "ocl": "Oct",
    "n0v": "Nov",
    "dcc": "Dec",
}


def _normalize_ocr_date_text(raw_text: str) -> str:
    """Clean gridline artifacts and common OCR month/separator typos in date strings."""
    cleaned = raw_text.strip(" :;|[]")
    cleaned = re.sub(r"\s*([/-])\s*", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    tokens = cleaned.split()
    fixed: list[str] = []
    for i, tok in enumerate(tokens):
        low = tok.lower()
        has_neighbor_digit = (i > 0 and any(ch.isdigit() for ch in tokens[i - 1])) or (
            i + 1 < len(tokens) and any(ch.isdigit() for ch in tokens[i + 1])
        )
        if has_neighbor_digit and low in _OCR_MONTH_TYPOS:
            fixed.append(_OCR_MONTH_TYPOS[low])
        else:
            fixed.append(tok)
    return " ".join(fixed)


def _extract_date_from_col(col_text: str) -> tuple[str | None, str | None, str | None]:
    """Return (full_date, partial_day_month, year_only) from a date cell string."""
    cleaned = _normalize_ocr_date_text(col_text)
    if not cleaned:
        return None, None, None

    if m_yr := re.fullmatch(r"((?:19|20)\d{2})(?:\s+(?:19|20)\d{2})*", cleaned):
        return None, None, m_yr.group(1)

    if m_full := LEADING_DATE_RE.search(cleaned):
        cand = re.sub(r"\s*([/-])\s*", r"\1", m_full.group("date").strip())
        if parse_flexible_date(cand) is not None:
            return cand, None, None

    if parse_flexible_date(cleaned) is not None:
        return cleaned, None, None

    if m_dm := re.fullmatch(r"(\d{1,2}\s+[A-Za-z]{3,9})", cleaned):
        partial = m_dm.group(1)
        if parse_flexible_date(f"{partial} 2020") is not None:
            return None, partial, None

    return None, None, None


def _split_merged_val_date_token(
    tok: OCRToken,
    val_end: float,
) -> tuple[OCRToken | None, OCRToken | None]:
    """Split a Value Date token that EasyOCR merged with the start of Description."""
    text = tok.text.strip()
    if not text:
        return None, None

    def _split_pair(val_part: str, desc_part: str) -> tuple[OCRToken, OCRToken | None]:
        v_tok = OCRToken(text=val_part.strip(), confidence=tok.confidence, x_min=tok.x_min, x_max=val_end - 2.0)
        d_clean = desc_part.strip()
        d_tok = (
            OCRToken(text=d_clean, confidence=tok.confidence, x_min=val_end, x_max=tok.x_max)
            if d_clean
            else None
        )
        return v_tok, d_tok

    # 1) Full leading date + description: "2 Jan 2013 TO CLEARING-HDF"
    m_full = re.match(
        r"^(\d{1,2}\s*[-/]\s*\d{1,2}\s*[-/]\s*\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}|"
        r"\d{1,2}-[A-Za-z]{3}-\d{2,4}|\d{4}-\d{1,2}-\d{1,2})\s+(.*)$",
        text,
    )
    if m_full and parse_flexible_date(_normalize_ocr_date_text(m_full.group(1))) is not None:
        return _split_pair(_normalize_ocr_date_text(m_full.group(1)), m_full.group(2))

    # 2) Clipped month + year + description: "Feb 2013 To CLEARING HDF"
    m_my = re.match(r"^([A-Za-z]{3,9}\s+(?:19|20)\d{2})\s+(.*)$", text)
    if m_my and parse_flexible_date(f"1 {_normalize_ocr_date_text(m_my.group(1))}") is not None:
        return _split_pair(_normalize_ocr_date_text(m_my.group(1)), m_my.group(2))

    # 3) Wrapped partial day + month + description: "12 Jan ATM WDL-..." or "11 Fcd AtM WDL-..."
    m_dm = re.match(r"^(\d{1,2}\s+[A-Za-z]{3,9})\s+(.*)$", text)
    if m_dm:
        norm_dm = _normalize_ocr_date_text(m_dm.group(1))
        if parse_flexible_date(f"{norm_dm} 2020") is not None:
            return _split_pair(norm_dm, m_dm.group(2))

    # 4) Wrapped year (with or without space) + description: "2013 MANICKTALA..." or "2013KOLKAIA"
    m_yr = re.match(r"^((?:19|20)\d{2})\s*(.*)$", text)
    if m_yr:
        return _split_pair(m_yr.group(1), m_yr.group(2))

    return None, tok


@dataclass(frozen=True)
class TableColumnLayout:
    """Horizontal column boundaries derived from a bank statement table header row."""

    header_row_idx: int
    end_header_row_idx: int
    page_number: int
    txn_date_end: float | None
    value_date_start: float | None
    value_date_end: float | None
    desc_start: float
    desc_end: float
    first_col: str
    second_col: str
    amt_bounds: tuple[tuple[str, float, float], ...]


def _detect_table_column_layouts(rows: list[OCRRow]) -> dict[int, TableColumnLayout]:
    """Build per-page column boundaries when statement headers have separate bbox tokens."""
    layouts: dict[int, TableColumnLayout] = {}

    debit_re = re.compile(r"^(?:deb[il1]t[hl1|]?|w[il1]thdrawal[s]?[hl1|]?|dr\.?)(?:\s*\(.*\))?$", re.IGNORECASE)
    credit_re = re.compile(r"^(?:cred[il1]t[hl1|]?|depos[il1]t[s]?[hl1|]?|cr\.?)(?:\s*\(.*\))?$", re.IGNORECASE)
    balance_re = re.compile(r"^(?:clos[il1]ng\s*)?(?:balanc[ce]|bal\.?)[hl1|]?(?:\s*\(.*\))?$", re.IGNORECASE)
    desc_re = re.compile(r"^(?:description|particulars|narration|details|remarks)$", re.IGNORECASE)
    ref_start_re = re.compile(r"^(?:ref(?:erence)?|ch(?:e)?q(?:ue)?)\b", re.IGNORECASE)
    ref_cont_re = re.compile(r"^(?:no\.?:?|number|/|i?ch(?:e)?q(?:ue)?|chq)$", re.IGNORECASE)
    txn_date_re = re.compile(r"^(?:txn|trans(?:action)?|post(?:ing)?)\s*date$", re.IGNORECASE)
    val_date_re = re.compile(r"^val(?:ue)?\s*date$", re.IGNORECASE)
    plain_date_re = re.compile(r"^date$", re.IGNORECASE)

    for r_idx, row in enumerate(rows):
        if row.page_number in layouts:
            continue
        tokens = row.tokens
        if len(tokens) < 3 or not all(t.x_max > 0 for t in tokens):
            continue

        spans: dict[str, tuple[float, float, int]] = {}
        amt_tok_ids: set[int] = set()
        k = 0
        n = len(tokens)
        while k < n:
            matched_role: str | None = None
            span_len = 1
            xmin = tokens[k].x_min
            xmax = tokens[k].x_max

            for try_len in (2, 1):
                if k + try_len > n:
                    continue
                if try_len == 2 and tokens[k + 1].x_min - tokens[k].x_max > 55:
                    continue
                phrase = " ".join(t.text.strip() for t in tokens[k : k + try_len]).strip(" |")
                cand_xmin = tokens[k].x_min
                cand_xmax = tokens[k + try_len - 1].x_max

                if txn_date_re.match(phrase):
                    matched_role = "txn_date"
                elif val_date_re.match(phrase):
                    matched_role = "value_date"
                elif try_len == 1 and debit_re.match(phrase):
                    matched_role = "debit"
                elif try_len == 1 and credit_re.match(phrase):
                    matched_role = "credit"
                elif try_len == 1 and balance_re.match(phrase):
                    matched_role = "balance"
                elif try_len == 1 and desc_re.match(phrase):
                    matched_role = "description"
                elif try_len == 1 and plain_date_re.match(phrase):
                    matched_role = "txn_date" if "txn_date" not in spans else "value_date"
                elif (
                    try_len == 1
                    and re.fullmatch(r"val(?:ue)?|txn|trans(?:action)?", phrase, re.IGNORECASE)
                    and r_idx + 1 < len(rows)
                    and rows[r_idx + 1].page_number == row.page_number
                    and any(
                        re.fullmatch(r"date", nt.text.strip(" |"), re.IGNORECASE)
                        and abs(nt.x_min - cand_xmin) <= 45
                        for nt in rows[r_idx + 1].tokens
                    )
                ):
                    matched_role = (
                        "value_date" if phrase.lower().startswith("val") else "txn_date"
                    )
                elif ref_start_re.match(phrase):
                    matched_role = "ref"
                    end_j = k + try_len
                    while end_j < n and tokens[end_j].x_min - cand_xmax <= 50:
                        nt = tokens[end_j].text.strip(" |")
                        if debit_re.match(nt) or credit_re.match(nt) or balance_re.match(nt):
                            break
                        if ref_cont_re.match(nt) or re.match(r"^[iI]?ch(?:e)?q", nt, re.IGNORECASE):
                            cand_xmax = max(cand_xmax, tokens[end_j].x_max)
                            end_j += 1
                            continue
                        break
                    span_len = end_j - k
                    xmin, xmax = cand_xmin, cand_xmax
                    break

                if matched_role is not None:
                    span_len = try_len
                    xmin, xmax = cand_xmin, cand_xmax
                    break

            if matched_role and matched_role not in spans:
                if matched_role in {"debit", "credit", "balance"}:
                    if k in amt_tok_ids:
                        k += span_len
                        continue
                    amt_tok_ids.add(k)
                spans[matched_role] = (xmin, xmax, k)
            k += span_len

        amt_roles = [r for r in ("debit", "credit", "balance") if r in spans]
        if len(amt_roles) < 2 or not any(r in spans for r in ("debit", "credit")):
            continue

        amt_cols = sorted(
            (
                (role, spans[role][0], spans[role][1], (spans[role][0] + spans[role][1]) / 2.0)
                for role in amt_roles
            ),
            key=lambda item: item[3],
        )
        steps = [amt_cols[i + 1][3] - amt_cols[i][3] for i in range(len(amt_cols) - 1)]
        avg_step = sum(steps) / len(steps) if steps else 140.0

        c0 = amt_cols[0][3]
        by_step = c0 - max(95.0, avg_step * 0.72)
        if "ref" in spans:
            r_xmin, r_xmax, _ = spans["ref"]
            r_c = (r_xmin + r_xmax) / 2.0
            first_left = min(c0 - 45.0, max(by_step, (r_c + c0) / 2.0, r_xmin + 45.0))
        elif "description" in spans:
            d_xmin, d_xmax, _ = spans["description"]
            d_c = (d_xmin + d_xmax) / 2.0
            first_left = min(c0 - 45.0, max(by_step, (d_c + c0) / 2.0))
        else:
            first_left = by_step

        amt_bounds: list[tuple[str, float, float]] = []
        for i, (role, _, _, center) in enumerate(amt_cols):
            b_start = first_left if i == 0 else (amt_cols[i - 1][3] + center) / 2.0
            b_end = float("inf") if i == len(amt_cols) - 1 else (center + amt_cols[i + 1][3]) / 2.0
            amt_bounds.append((role, b_start, b_end))

        desc_xmin = spans["description"][0] if "description" in spans else None
        val_xmin = spans["value_date"][0] if "value_date" in spans else None
        ref_xmin = spans["ref"][0] if "ref" in spans else None

        txn_date_end: float | None = None
        if val_xmin is not None:
            txn_date_end = val_xmin - 2.0
        elif desc_xmin is not None:
            txn_date_end = desc_xmin - 2.0
        elif "txn_date" in spans:
            txn_date_end = spans["txn_date"][1] + 40.0

        value_date_start = txn_date_end if val_xmin is not None else None
        value_date_end = (
            (desc_xmin - 2.0 if desc_xmin is not None else first_left)
            if val_xmin is not None
            else None
        )
        desc_start = (
            value_date_end
            if value_date_end is not None
            else (txn_date_end if txn_date_end is not None else 0.0)
        )
        desc_end = (ref_xmin - 5.0) if ref_xmin is not None else first_left

        end_header_idx = r_idx
        if r_idx + 1 < len(rows):
            next_row = rows[r_idx + 1]
            nt = next_row.text.strip()
            if (
                next_row.page_number == row.page_number
                and not re.search(r"\d", nt)
                and len(nt) <= 30
                and re.search(r"\b(?:no\.?|date|amt|amount|rs\.?|inr)\b", nt, re.IGNORECASE)
            ):
                end_header_idx = r_idx + 1

        dr_cr = [r for r, _, _ in amt_bounds if r in {"debit", "credit"}]
        first_col = dr_cr[0] if dr_cr else "debit"
        second_col = dr_cr[1] if len(dr_cr) > 1 else ("credit" if first_col == "debit" else "debit")

        layouts[row.page_number] = TableColumnLayout(
            header_row_idx=r_idx,
            end_header_row_idx=end_header_idx,
            page_number=row.page_number,
            txn_date_end=txn_date_end,
            value_date_start=value_date_start,
            value_date_end=value_date_end,
            desc_start=desc_start,
            desc_end=desc_end,
            first_col=first_col,
            second_col=second_col,
            amt_bounds=tuple(amt_bounds),
        )

    # Reuse Page 1 column geometry for continuation pages that omit a repeated header row.
    first_layout = layouts.get(1) or (next(iter(layouts.values())) if layouts else None)
    if first_layout is not None:
        for row in rows:
            if row.page_number not in layouts:
                layouts[row.page_number] = TableColumnLayout(
                    header_row_idx=-1,
                    end_header_row_idx=-1,
                    page_number=row.page_number,
                    txn_date_end=first_layout.txn_date_end,
                    value_date_start=first_layout.value_date_start,
                    value_date_end=first_layout.value_date_end,
                    desc_start=first_layout.desc_start,
                    desc_end=first_layout.desc_end,
                    first_col=first_layout.first_col,
                    second_col=first_layout.second_col,
                    amt_bounds=first_layout.amt_bounds,
                )

    return layouts


def _parse_cell_amount(tokens: list[OCRToken]) -> tuple[float | None, bool, bool]:
    """Parse monetary tokens in a single column cell -> (value, cell_present, is_valid_number)."""
    if not tokens:
        return None, False, True
    raw_parts = [t.text.strip() for t in tokens if t.text.strip()]
    if not raw_parts:
        return None, False, True
    joined = "".join(
        p if (i > 0 and p.startswith((".", ","))) else ((" " + p) if i > 0 else p)
        for i, p in enumerate(raw_parts)
    ).strip(" |[]")
    if not joined:
        return None, False, True
    if joined in {"-", "—", "–"} or joined.lower() == "nil":
        return 0.0, True, True
    parsed, is_num = _parse_numeric_or_raw(joined)
    if is_num and isinstance(parsed, float):
        return parsed, True, True
    return None, True, False


def _detect_txn_column_order(rows: list[OCRRow]) -> tuple[str, str]:
    """Identify whether table columns list Credit/Deposit before Debit/Withdrawal or vice versa."""
    for row in rows:
        lowered = row.text.lower()
        has_credit = any(w in lowered for w in ("credit", "deposit", "deposits"))
        has_debit = any(w in lowered for w in ("debit", "withdrawal", "withdrawals"))
        if has_credit and has_debit:
            c_idx = min([lowered.find(w) for w in ("credit", "deposit") if w in lowered])
            d_idx = min([lowered.find(w) for w in ("debit", "withdrawal") if w in lowered])
            if c_idx < d_idx:
                return "credit", "debit"
            return "debit", "credit"
    return "debit", "credit"


def _parse_transaction_row(
    row: OCRRow,
    first_col: str,
    second_col: str,
) -> BankTransaction | None:
    """Parse a transaction line starting with a date into structured debit/credit/balance."""
    line = row.text.strip()
    lowered = line.lower()
    if any(skip in lowered for skip in ("statement period", "opening balance", "closing balance", "statement from")):
        return None

    date_match = LEADING_DATE_RE.match(line)
    if not date_match:
        return None

    txn_date = re.sub(r"\s*([/-])\s*", r"\1", date_match.group("date").strip())
    remainder = line[date_match.end():].strip()
    if not remainder:
        return BankTransaction(
            transaction_date=txn_date,
            description=None,
            source_text=row.text,
            ocr_confidence=row.average_confidence,
            validation_status="Needs Review",
            validation_message="Transaction row missing description and amounts.",
        )

    # Keep track of Cr/Dr suffix attached to amounts before splitting trailing numeric tokens.
    tokens = remainder.split()
    # Merge standalone "Cr"/"Dr" suffix token onto its preceding numeric token.
    merged_tokens: list[str] = []
    for tok in tokens:
        if merged_tokens and tok.lower().rstrip(".") in {"cr", "dr"} and re.search(r"\d", merged_tokens[-1]):
            merged_tokens[-1] = f"{merged_tokens[-1]} {tok}"
        else:
            merged_tokens.append(tok)

    numeric_tail: list[tuple[float, str | None]] = []
    idx = len(merged_tokens) - 1
    while idx >= 0 and len(numeric_tail) < 3:
        tok = merged_tokens[idx]
        if tok in {"-", "—", "–"} or tok.lower() == "nil":
            numeric_tail.append((0.0, None))
            idx -= 1
            continue
        if AMOUNT_TOKEN_RE.match(tok):
            cr_dr_m = re.search(r"\b(cr|dr)\b\.?$", tok, re.IGNORECASE)
            marker = cr_dr_m.group(1).lower() if cr_dr_m else None
            parsed, ok = _parse_numeric_or_raw(tok)
            if ok and isinstance(parsed, float):
                numeric_tail.append((parsed, marker))
                idx -= 1
                continue
        break

    numeric_tail.reverse()
    desc_tokens = merged_tokens[: idx + 1]
    description = " ".join(desc_tokens).strip(" -|") or None

    debit_amt: float | None = None
    credit_amt: float | None = None
    balance_amt: float | None = None
    txn_status = "Valid"
    txn_msg: str | None = None

    if len(numeric_tail) == 3:
        (col1_val, _), (col2_val, _), (bal_val, _) = numeric_tail
        if first_col == "credit":
            credit_amt, debit_amt = col1_val, col2_val
        else:
            debit_amt, credit_amt = col1_val, col2_val
        balance_amt = bal_val
    elif len(numeric_tail) == 2:
        (amt, marker), (balance_amt, _) = numeric_tail
        if marker == "cr" or (marker is None and re.search(r"\b(cr|credit|salary|deposit|neft\s*cr|imps\s*cr)\b", remainder, re.IGNORECASE)):
            credit_amt = amt
            debit_amt = 0.0
        elif marker == "dr" or (marker is None and re.search(r"\b(dr|debit|withdrawal|rent|purchase|pos|atm|upi)\b", remainder, re.IGNORECASE)):
            debit_amt = amt
            credit_amt = 0.0
        else:
            debit_amt = amt
            txn_status = "Needs Review"
            txn_msg = "Could not distinguish Debit vs Credit column cleanly."
    elif len(numeric_tail) == 1:
        debit_amt = numeric_tail[0][0]
        txn_status = "Needs Review"
        txn_msg = "Only one numeric amount detected in transaction row."
    else:
        txn_status = "Invalid"
        txn_msg = "No valid numeric amount found in transaction row."

    if (debit_amt is not None and debit_amt < 0) or (credit_amt is not None and credit_amt < 0):
        txn_status = "Invalid"
        txn_msg = "Negative transaction debit/credit amount."

    return BankTransaction.model_construct(
        transaction_date=txn_date,
        description=description,
        debit_amount=debit_amt,
        credit_amount=credit_amt,
        balance=balance_amt,
        source_text=row.text,
        ocr_confidence=row.average_confidence,
        validation_status=txn_status,
        validation_message=txn_msg,
    )


def _parse_bank_transactions_with_layout(
    rows: list[OCRRow],
    fallback_first_col: str,
    fallback_second_col: str,
) -> list[BankTransaction]:
    """Parse transaction table rows using header column geometry when available, else text fallback."""
    layouts = _detect_table_column_layouts(rows)
    if not layouts:
        txns: list[BankTransaction] = []
        for row in rows:
            txn = _parse_transaction_row(row, fallback_first_col, fallback_second_col)
            if txn is not None:
                txns.append(txn)
        return txns

    transactions: list[BankTransaction] = []
    pending_partial_date: str | None = None
    pending_date_base_status: tuple[str, str | None] = ("Valid", None)

    skip_phrases = (
        "statement period",
        "opening balance",
        "closing balance",
        "statement from",
        "end of statement",
        "brought forward",
        "carried forward",
        "computer generated",
        "disclaimer",
    )

    for r_idx, row in enumerate(rows):
        layout = layouts.get(row.page_number)
        if layout is None:
            txn = _parse_transaction_row(row, fallback_first_col, fallback_second_col)
            if txn is not None:
                transactions.append(txn)
                pending_partial_date = None
            continue

        if layout.header_row_idx >= 0 and row.page_number == layout.page_number and r_idx <= layout.end_header_row_idx:
            continue

        row_lower = row.text.strip().lower()
        if any(skip in row_lower for skip in skip_phrases) or re.match(r"^(?:page\s*\d+|total\b)", row_lower):
            pending_partial_date = None
            continue

        # Fallback for single-line space-padded rows (no Value Date column) where all 3 numeric columns
        # are filled or a single merged token spans across date + description + amount columns.
        if len(row.tokens) <= 2 or (
            len(row.tokens) <= 3
            and any(t.x_max > layout.desc_end + 80 for t in row.tokens if LEADING_DATE_RE.match(t.text.strip()))
        ):
            fallback_txn = _parse_transaction_row(row, layout.first_col, layout.second_col)
            if fallback_txn is not None:
                transactions.append(fallback_txn)
                pending_partial_date = None
                continue
        elif layout.value_date_start is None and LEADING_DATE_RE.match(row.text.strip()):
            fallback_txn = _parse_transaction_row(row, layout.first_col, layout.second_col)
            if (
                fallback_txn is not None
                and fallback_txn.debit_amount is not None
                and fallback_txn.credit_amount is not None
                and fallback_txn.balance is not None
            ):
                transactions.append(fallback_txn)
                pending_partial_date = None
                continue

        txn_date_toks: list[OCRToken] = []
        val_date_toks: list[OCRToken] = []
        desc_toks: list[OCRToken] = []
        amt_toks: dict[str, list[OCRToken]] = {"debit": [], "credit": [], "balance": []}

        for tok in row.tokens:
            cx = (tok.x_min + tok.x_max) / 2.0 if tok.x_max > 0 else tok.x_min
            placed = False
            for role, b_start, b_end in layout.amt_bounds:
                if b_start <= cx < b_end:
                    amt_toks[role].append(tok)
                    placed = True
                    break
            if placed:
                continue
            if layout.txn_date_end is not None and cx < layout.txn_date_end:
                txn_date_toks.append(tok)
            elif (
                layout.value_date_start is not None
                and layout.value_date_end is not None
                and layout.value_date_start <= cx < layout.value_date_end
            ):
                if tok.x_max > layout.value_date_end + 10:
                    v_tok, d_tok = _split_merged_val_date_token(tok, layout.value_date_end)
                    if v_tok is not None:
                        val_date_toks.append(v_tok)
                    if d_tok is not None:
                        desc_toks.append(d_tok)
                else:
                    val_date_toks.append(tok)
            elif cx < layout.desc_end:
                if (
                    layout.value_date_end is not None
                    and tok.x_min < layout.value_date_end - 25
                    and tok.x_max > layout.value_date_end + 10
                    and not val_date_toks
                ):
                    v_tok, d_tok = _split_merged_val_date_token(tok, layout.value_date_end)
                    if v_tok is not None:
                        val_date_toks.append(v_tok)
                    if d_tok is not None:
                        desc_toks.append(d_tok)
                else:
                    desc_toks.append(tok)

        debit_val, debit_present, debit_ok = _parse_cell_amount(amt_toks["debit"])
        credit_val, credit_present, credit_ok = _parse_cell_amount(amt_toks["credit"])
        bal_val, bal_present, _ = _parse_cell_amount(amt_toks["balance"])
        has_any_amount = debit_present or credit_present or bal_present

        txn_date_str = " ".join(t.text.strip() for t in txn_date_toks).strip()
        val_date_str = " ".join(t.text.strip() for t in val_date_toks).strip()
        t_full, t_partial, t_year = _extract_date_from_col(txn_date_str)
        v_full, v_partial, v_year = _extract_date_from_col(val_date_str)

        new_date: str | None = None
        new_partial: str | None = None
        incomplete_date_note: str | None = None
        if t_full is not None:
            new_date = t_full
        elif t_partial is not None and (has_any_amount or v_full or v_partial or v_year):
            if v_full is not None:
                v_dt = parse_flexible_date(v_full)
                if v_dt is not None and parse_flexible_date(f"{t_partial} {v_dt.year}") is not None:
                    new_date = f"{t_partial} {v_dt.year}"
            if new_date is None and v_year is not None and parse_flexible_date(f"{t_partial} {v_year}") is not None:
                new_date = f"{t_partial} {v_year}"
            if new_date is None:
                new_partial = t_partial
                new_date = t_partial
        elif v_full is not None and has_any_amount:
            new_date = v_full
        elif v_partial is not None and has_any_amount:
            new_partial = v_partial
            new_date = v_partial
        elif (
            (debit_val is not None or credit_val is not None or bal_val is not None)
            and _normalize_ocr_date_text(txn_date_str or val_date_str)
            and re.fullmatch(
                r"(?:[A-Za-z]{3,9}\s+\d{2,4}|\d{1,2}[-/]\d{1,2}(?:[-/]\d{2,4})?)",
                _normalize_ocr_date_text(txn_date_str or val_date_str),
            )
        ):
            # Start a separate transaction row when EasyOCR clipped the leading day (e.g. "Feb 2013")
            # so amounts never get dropped and trailing description lines do not bleed into the prior row.
            clipped_date = _normalize_ocr_date_text(txn_date_str or val_date_str)
            new_date = clipped_date
            incomplete_date_note = f"Incomplete transaction date '{clipped_date}' (day missing or unreadable)."

        if new_date is not None or incomplete_date_note is not None:
            base_status = "Valid"
            base_msg: str | None = None
            if not debit_ok or not credit_ok:
                base_status = "Invalid"
                base_msg = "Unparseable debit or credit amount in transaction row."
            elif debit_val is not None and credit_val is None:
                credit_val = 0.0
            elif credit_val is not None and debit_val is None:
                debit_val = 0.0
            elif debit_val is None and credit_val is None:
                base_status = "Invalid"
                base_msg = "No valid numeric amount found in transaction row."

            if (debit_val is not None and debit_val < 0) or (credit_val is not None and credit_val < 0):
                base_status = "Invalid"
                base_msg = "Negative transaction debit/credit amount."

            if incomplete_date_note is not None:
                pending_partial_date = None
                txn_status = "Invalid"
                txn_msg = base_msg or incomplete_date_note
            elif new_partial is not None:
                pending_partial_date = new_partial
                pending_date_base_status = (base_status, base_msg)
                txn_status = "Invalid" if base_status == "Invalid" else "Needs Review"
                txn_msg = base_msg or "Transaction year wrapped onto continuation line."
            else:
                pending_partial_date = None
                txn_status = base_status
                txn_msg = base_msg

            desc_text = " ".join(t.text.strip() for t in desc_toks).strip(" |") or None
            transactions.append(
                BankTransaction.model_construct(
                    transaction_date=new_date,
                    description=desc_text,
                    debit_amount=debit_val,
                    credit_amount=credit_val,
                    balance=bal_val,
                    source_text=row.text,
                    ocr_confidence=row.average_confidence,
                    validation_status=txn_status,  # type: ignore[arg-type]
                    validation_message=txn_msg,
                )
            )
            continue

        # Fold wrapped year token and continuation description lines into previous transaction.
        if transactions and not has_any_amount:
            prev = transactions[-1]
            changed = False
            if pending_partial_date is not None:
                yr = t_year or v_year
                if yr:
                    completed = f"{pending_partial_date} {yr}"
                    if parse_flexible_date(completed) is not None:
                        prev.transaction_date = completed
                        prev.validation_status = pending_date_base_status[0]  # type: ignore[assignment]
                        prev.validation_message = pending_date_base_status[1]
                        pending_partial_date = None
                        changed = True

            extra_desc = " ".join(t.text.strip() for t in desc_toks).strip(" |")
            if extra_desc:
                prev.description = f"{prev.description} {extra_desc}".strip() if prev.description else extra_desc
                changed = True

            if changed:
                prev.source_text = f"{prev.source_text} | {row.text}" if prev.source_text else row.text

    return transactions


def extract_bank_statement(
    raw_text: str,
    ocr_result: OCRDocumentResult | dict[str, Any] | None = None,
) -> tuple[dict[str, ExtractedField], BankStatementData, list[BankTransaction], list[str]]:
    """Extract Bank Statement header fields, masked account number, and transaction records."""
    rows = _build_ocr_rows(raw_text, ocr_result)
    matches: dict[str, list[tuple[Any, str, float | None, bool]]] = {}

    from_to_re = re.compile(
        r"\bfr[o0]m\s*:?\s*((?:\d{1,2}[\s/\-])?[A-Za-z0-9]{1,9}[\s/\-]\d{2,4})\s+(?:to|t0|-|–)\s*:?\s*"
        r"((?:\d{1,2}[\s/\-])?[A-Za-z0-9]{1,9}[\s/\-]\d{2,4})\b",
        re.IGNORECASE,
    )

    for row in rows:
        extracted_pairs = _extract_label_value_from_tokens(row, BANK_TOKEN_LABELS, BANK_STOP_RE)
        for field_name, raw_val, src_text, conf in extracted_pairs:
            if field_name == "account_number_masked":
                masked = mask_account_number(raw_val)
                if masked:
                    _record_match(matches, field_name, masked, src_text, conf)
            elif field_name in {"opening_balance", "closing_balance"}:
                parsed, is_num = _parse_numeric_or_raw(raw_val)
                if parsed is not None:
                    _record_match(matches, field_name, parsed, src_text, conf, is_numeric_valid=is_num)
            elif field_name == "statement_period":
                cleaned_period = re.sub(r"\bt0\b", "to", raw_val, flags=re.IGNORECASE)
                _record_match(matches, field_name, cleaned_period, src_text, conf)
            elif field_name in {"statement_start_date", "statement_end_date"}:
                _record_match(matches, field_name, _normalize_ocr_date_text(raw_val), src_text, conf)
            elif field_name == "currency":
                norm_cur = _detect_currency_token(raw_val) or raw_val.strip().upper()
                _record_match(matches, field_name, norm_cur, src_text, conf)
            else:
                _record_match(matches, field_name, raw_val, src_text, conf)

        # Fallback for inline "From 01 Oct 2026 To 30 Nov 2026" (including "t0" OCR typo) without "Statement Period:" label
        if "statement_period" not in matches:
            if m_ft := from_to_re.search(row.text):
                d1 = _normalize_ocr_date_text(m_ft.group(1))
                d2 = _normalize_ocr_date_text(m_ft.group(2))
                period_str = f"{d1} to {d2}"
                _record_match(matches, "statement_period", period_str, row.text, row.average_confidence)

        # Plain-text single-line fallback without colon (e.g., "Closing Balance 1,26,000.00 Cr")
        if len(row.tokens) == 1:
            line = row.text.strip()
            for field_name, pat in BANK_TOKEN_LABELS:
                if field_name in matches:
                    continue
                no_colon_pat = re.compile(
                    pat.pattern.replace(r"(?:\s*[:;\-]\s*(.*)?)?$", r"\s+(.+)$"),
                    re.IGNORECASE,
                )
                m_nc = no_colon_pat.match(line)
                if m_nc and m_nc.group(1).strip():
                    raw_val = m_nc.group(1).strip(" :;-")
                    stop_m = BANK_STOP_RE.search(raw_val)
                    if stop_m and stop_m.start() > 0:
                        raw_val = raw_val[: stop_m.start()].strip()
                    if raw_val:
                        if field_name == "account_number_masked":
                            masked = mask_account_number(raw_val)
                            if masked:
                                _record_match(matches, field_name, masked, line, row.average_confidence)
                        elif field_name in {"opening_balance", "closing_balance"}:
                            parsed, is_num = _parse_numeric_or_raw(raw_val)
                            if parsed is not None:
                                _record_match(matches, field_name, parsed, line, row.average_confidence, is_numeric_valid=is_num)
                        elif field_name == "statement_period":
                            cleaned_period = re.sub(r"\bt0\b", "to", raw_val, flags=re.IGNORECASE)
                            _record_match(matches, field_name, cleaned_period, line, row.average_confidence)
                        elif field_name in {"statement_start_date", "statement_end_date"}:
                            _record_match(matches, field_name, _normalize_ocr_date_text(raw_val), line, row.average_confidence)
                        elif field_name == "currency":
                            norm_cur = _detect_currency_token(raw_val) or raw_val.strip().upper()
                            _record_match(matches, field_name, norm_cur, line, row.average_confidence)
                        else:
                            _record_match(matches, field_name, raw_val, line, row.average_confidence)

    # Header fallback for bank_name (explicit bank names or "* Bank" / "* FinBank").
    if "bank_name" not in matches:
        for row in rows[:8]:
            line = row.text.strip()
            lowered = line.lower()
            matched_known = next((b for b in BANK_NAME_HINTS if b in lowered), None)
            if matched_known or re.search(r"\b(bank|finbank)\b", lowered):
                cleaned_bank = re.sub(
                    r"\s*[-|:]?\s*(?:account\s*statement|statement\s*of\s*account|statement\s+fr[o0]m\b|statement$|page\s*\d+).*$",
                    "",
                    line,
                    flags=re.IGNORECASE,
                ).strip()
                cleaned_bank = re.sub(
                    r"\s*[-|:]+\s*bank\s*statement.*$",
                    "",
                    cleaned_bank,
                    flags=re.IGNORECASE,
                ).strip()
                if cleaned_bank:
                    _record_match(matches, "bank_name", cleaned_bank, line, row.average_confidence)
                    break

    # Summary-table header-alignment fallback for closing_balance when value sits on the row below.
    if "closing_balance" not in matches:
        for r_idx, row in enumerate(rows[:-1]):
            for tok in row.tokens:
                if re.search(r"\bclosing\s*bal(?:ance)?\b", tok.text, re.IGNORECASE):
                    next_row = rows[r_idx + 1]
                    for n_tok in next_row.tokens:
                        if tok.x_max > 0 and n_tok.x_max > 0 and abs(n_tok.x_min - tok.x_min) > 160:
                            continue
                        parsed, is_num = _parse_numeric_or_raw(n_tok.text)
                        if is_num and isinstance(parsed, float):
                            _record_match(
                                matches,
                                "closing_balance",
                                parsed,
                                f"{tok.text}: {n_tok.text}",
                                n_tok.confidence,
                                is_numeric_valid=True,
                            )
                            break
                    break

    # Fallback for "Balance as on <date> : <amount>" -> maps start date to opening_balance
    # and end date to closing_balance so Opening Balance is never mislabelled as Closing Balance.
    if "statement_period" in matches:
        period_val = str(matches["statement_period"][0][0])
        period_src = str(matches["statement_period"][0][1])
        period_conf = matches["statement_period"][0][2]
        period_parts = [
            p.strip()
            for p in re.split(r"\b(?:to|t0)\b|\s+-\s+|\s+–\s+", period_val, flags=re.IGNORECASE)
            if p.strip()
        ]
        period_start_txt = _normalize_ocr_date_text(period_parts[0]) if len(period_parts) == 2 else None
        period_end_txt = _normalize_ocr_date_text(period_parts[1]) if len(period_parts) == 2 else None
        period_start = parse_flexible_date(period_start_txt) if period_start_txt else None
        period_end = parse_flexible_date(period_end_txt) if period_end_txt else None

        if period_start_txt and "statement_start_date" not in matches:
            _record_match(matches, "statement_start_date", period_start_txt, period_src, period_conf)
        if period_end_txt and "statement_end_date" not in matches:
            _record_match(matches, "statement_end_date", period_end_txt, period_src, period_conf)

        if period_start is not None or period_end is not None:
            bal_as_on_re = re.compile(
                r"\bbalance\s+as\s+(?:on|of)\s+(\d{1,2}[\s/\-][A-Za-z0-9]{2,9}[\s/\-]\d{2,4})\s*[:\-]?\s*"
                r"(-?(?:rs\.?|inr|₹)?\s*[\d,.oO]+(?:\s*(?:cr|dr))?)",
                re.IGNORECASE,
            )
            for row in rows:
                if m_bal := bal_as_on_re.search(row.text):
                    bal_date = parse_flexible_date(_normalize_ocr_date_text(m_bal.group(1)))
                    if period_end is not None and bal_date == period_end and "closing_balance" not in matches:
                        parsed, is_num = _parse_numeric_or_raw(m_bal.group(2))
                        if parsed is not None:
                            _record_match(
                                matches,
                                "closing_balance",
                                parsed,
                                row.text,
                                row.average_confidence,
                                is_numeric_valid=is_num,
                            )
                    elif period_start is not None and bal_date == period_start and "opening_balance" not in matches:
                        parsed, is_num = _parse_numeric_or_raw(m_bal.group(2))
                        if parsed is not None:
                            _record_match(
                                matches,
                                "opening_balance",
                                parsed,
                                row.text,
                                row.average_confidence,
                                is_numeric_valid=is_num,
                            )
    elif "statement_start_date" in matches and "statement_end_date" in matches:
        s_txt = str(matches["statement_start_date"][0][0])
        e_txt = str(matches["statement_end_date"][0][0])
        _record_match(
            matches,
            "statement_period",
            f"{s_txt} to {e_txt}",
            f"{s_txt} to {e_txt}",
            matches["statement_start_date"][0][2],
        )

    if "currency" not in matches:
        for row in rows:
            detected_cur = _detect_currency_token(row.text)
            if detected_cur:
                _record_match(matches, "currency", detected_cur, row.text, row.average_confidence)
                break

    first_col, second_col = _detect_txn_column_order(rows)
    transactions = _parse_bank_transactions_with_layout(rows, first_col, second_col)

    # Fallback when the statement prints no explicit Closing Balance summary row:
    # use the running Balance column value from the chronologically last transaction row.
    if "closing_balance" not in matches:
        bal_txns = [t for t in transactions if isinstance(t.balance, (int, float))]
        if bal_txns:
            first_bal_txn = bal_txns[0]
            last_bal_txn = bal_txns[-1]
            first_dt = parse_flexible_date(first_bal_txn.transaction_date) if first_bal_txn.transaction_date else None
            last_dt = parse_flexible_date(last_bal_txn.transaction_date) if last_bal_txn.transaction_date else None
            chosen_txn = (
                first_bal_txn
                if (first_dt is not None and last_dt is not None and first_dt > last_dt)
                else last_bal_txn
            )
            bal_date_label = chosen_txn.transaction_date or "final transaction"
            _record_match(
                matches,
                "closing_balance",
                float(chosen_txn.balance),  # type: ignore[arg-type]
                f"Final ledger balance ({bal_date_label}): {chosen_txn.balance:.2f}",
                chosen_txn.ocr_confidence,
                is_numeric_valid=True,
            )

    fields, conflicts = _resolve_field_matches(BANK_STATEMENT_FIELDS, matches)

    opening_val = fields["opening_balance"].value
    safe_opening = float(opening_val) if isinstance(opening_val, (int, float)) else None
    closing_val = fields["closing_balance"].value
    safe_closing = float(closing_val) if isinstance(closing_val, (int, float)) else None

    valid_schema_txns: list[BankTransaction] = []
    for txn in transactions:
        try:
            valid_schema_txns.append(BankTransaction.model_validate(txn.model_dump()))
        except Exception:
            continue

    start_val = (
        str(fields["statement_start_date"].value)
        if fields["statement_start_date"].value is not None
        else None
    )
    end_val = (
        str(fields["statement_end_date"].value)
        if fields["statement_end_date"].value is not None
        else None
    )
    safe_start = start_val if (start_val and parse_flexible_date(start_val) is not None) else None
    safe_end = end_val if (end_val and parse_flexible_date(end_val) is not None) else None

    structured = BankStatementData(
        account_holder_name=(
            str(fields["account_holder_name"].value)
            if fields["account_holder_name"].value is not None
            else None
        ),
        bank_name=str(fields["bank_name"].value) if fields["bank_name"].value is not None else None,
        account_number_masked=(
            str(fields["account_number_masked"].value)
            if fields["account_number_masked"].value is not None
            else None
        ),
        statement_period=(
            str(fields["statement_period"].value)
            if fields["statement_period"].value is not None
            else None
        ),
        statement_start_date=safe_start,
        statement_end_date=safe_end,
        opening_balance=safe_opening,
        closing_balance=safe_closing,
        currency=str(fields["currency"].value) if fields["currency"].value is not None else None,
        transactions=valid_schema_txns,
    )
    return fields, structured, transactions, conflicts


# =====================================================================
# PAN CARD EXTRACTION
# =====================================================================

PAN_FIELDS = ("name", "pan_number", "date_of_birth")


def _is_pan_noise(line: str) -> bool:
    normalized = re.sub(r"[^a-z0-9\s.]", "", line.lower()).strip()
    return (
        normalized in PAN_NOISE_LINES
        or "income tax" in normalized
        or "permanent account" in normalized
        or "govt" in normalized
        or "government of india" in normalized
        or "signature" in normalized
    )


def extract_pan_card(
    raw_text: str,
    ocr_result: OCRDocumentResult | dict[str, Any] | None = None,
) -> tuple[dict[str, ExtractedField], PANCardData, list[str]]:
    """Extract Name, PAN Number, and Date of Birth across labeled, bilingual & unlabeled PAN layouts."""
    rows = _build_ocr_rows(raw_text, ocr_result)
    matches: dict[str, list[tuple[Any, str, float | None, bool]]] = {}

    pan_label_re = re.compile(
        r"^(?:pan(?:\s*(?:no\.?|number))?|permanent\s*account\s*number)\s*[:;\-]?\s*([A-Za-z0-9\- ]+)$",
        re.IGNORECASE,
    )
    name_label_re = re.compile(
        r"^(?:.*/\s*)?(?:applicant\s*)?(?:name|narne|nane)\s*[:;\-]?\s*(.*)$",
        re.IGNORECASE,
    )
    father_label_re = re.compile(
        r"^(?:.*/\s*)?father'?s?\s*(?:name|narne|nane)\b",
        re.IGNORECASE,
    )
    dob_label_re = re.compile(
        r"^(?:.*/\s*)?(?:date\s*of\s*b[il1]r?th|data\s*of\s*birth|d\.?o\.?b\.?)\s*[:;\-]?\s*(.*)$",
        re.IGNORECASE,
    )

    father_line_indices: set[int] = set()
    for idx, row in enumerate(rows):
        line = row.text.strip()
        lowered = line.lower()

        if father_label_re.search(line) or "father" in lowered:
            father_line_indices.add(idx)
            if idx + 1 < len(rows):
                father_line_indices.add(idx + 1)

        # 1. PAN number (exact spaced/unspaced regex anywhere, or explicit labeled fallback)
        pan_hits = PAN_EXACT_RE.findall(line.upper())
        for hit in pan_hits:
            compact_pan = re.sub(r"\s+", "", hit)
            _record_match(matches, "pan_number", compact_pan, row.text, row.average_confidence)
        if not pan_hits:
            if m_pan := pan_label_re.match(line):
                candidate = m_pan.group(1).strip().upper().replace(" ", "")
                if candidate and candidate.lower() != "card":
                    _record_match(matches, "pan_number", candidate, row.text, row.average_confidence)

        # 2. Name (exclude Father's Name)
        if idx not in father_line_indices and "father" not in lowered:
            if m_name := name_label_re.match(line):
                inline_name = m_name.group(1).strip()
                if inline_name and not _is_pan_noise(inline_name):
                    _record_match(matches, "name", inline_name, row.text, row.average_confidence)
                elif not inline_name and idx + 1 < len(rows) and (idx + 1) not in father_line_indices:
                    next_row = rows[idx + 1]
                    if not _is_pan_noise(next_row.text) and not PAN_EXACT_RE.search(next_row.text.upper()):
                        _record_match(matches, "name", next_row.text.strip(), next_row.text, next_row.average_confidence)

        # 3. Date of Birth (inline or next line)
        if m_dob := dob_label_re.match(line):
            inline_dob = re.sub(r"\s*([/-])\s*", r"\1", m_dob.group(1).strip())
            if inline_dob:
                _record_match(matches, "date_of_birth", inline_dob, row.text, row.average_confidence)
            elif idx + 1 < len(rows):
                next_row = rows[idx + 1]
                clean_dob = re.sub(r"\s*([/-])\s*", r"\1", next_row.text.strip())
                _record_match(matches, "date_of_birth", clean_dob, next_row.text, next_row.average_confidence)
        elif "date_of_birth" not in matches and not re.search(r"\b(issue|print|generated|download)\b", lowered):
            if m_date := DOB_CANDIDATE_RE.search(line):
                clean_dob = re.sub(r"\s*([/-])\s*", r"\1", m_date.group(1).strip())
                _record_match(matches, "date_of_birth", clean_dob, row.text, row.average_confidence)

    # Heuristic fallback for unlabeled modern PAN card layouts (skipping Father's Name lines).
    if "name" not in matches:
        for idx, row in enumerate(rows):
            if idx in father_line_indices:
                continue
            line = row.text.strip()
            if (
                not _is_pan_noise(line)
                and not PAN_EXACT_RE.search(line.upper())
                and not DOB_CANDIDATE_RE.search(line)
                and re.fullmatch(r"[A-Za-z][A-Za-z\s.]{2,45}", line)
            ):
                _record_match(matches, "name", line, row.text, row.average_confidence)
                break

    fields, conflicts = _resolve_field_matches(PAN_FIELDS, matches)

    safe_pan = fields["pan_number"].value
    safe_dob = fields["date_of_birth"].value
    safe_name = str(fields["name"].value) if fields["name"].value is not None else None

    try:
        structured = PANCardData(name=safe_name, pan_number=safe_pan, date_of_birth=safe_dob)
    except Exception:
        structured = PANCardData.model_construct(
            name=safe_name,
            pan_number=None,
            date_of_birth=None,
        )

    return fields, structured, conflicts


# =====================================================================
# DISPATCHER
# =====================================================================


def extract_document_fields(
    document_type: DocumentType,
    raw_text: str,
    ocr_result: OCRDocumentResult | dict[str, Any] | None = None,
) -> tuple[dict[str, ExtractedField], Any, list[BankTransaction], list[str]]:
    """Run Stage 1 Regex extraction for the given document type without inventing missing values."""
    if document_type == "Salary Slip":
        fields, structured, conflicts = extract_salary_slip(raw_text, ocr_result=ocr_result)
        return fields, structured, [], conflicts

    if document_type == "Bank Statement":
        fields, structured, txns, conflicts = extract_bank_statement(raw_text, ocr_result=ocr_result)
        return fields, structured, txns, conflicts

    if document_type == "PAN Card":
        fields, structured, conflicts = extract_pan_card(raw_text, ocr_result=ocr_result)
        return fields, structured, [], conflicts

    return {}, {}, [], []
