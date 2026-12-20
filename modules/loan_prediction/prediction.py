"""Inference helpers and model attribution wrapping the trained loan approval model."""

from typing import Any

import numpy as np

from .preprocessing import FEATURE_ORDER, LoanModelArtifacts, prepare_feature_dataframe

_HUMAN_FEATURE_LABELS: dict[str, str] = {
    "loan_percent_income": "Loan-to-Income Ratio",
    "loan_grade": "Assigned Loan Grade",
    "loan_int_rate": "Assigned Interest Rate",
    "person_income": "Verified Annual Income",
    "loan_amnt": "Requested Loan Amount",
    "person_home_ownership": "Home Ownership Status",
    "person_emp_length": "Employment Length",
    "cb_person_cred_hist_length": "Credit History Length",
    "loan_intent": "Loan Purpose",
    "person_age": "Applicant Age",
}


def format_inr_amount(amount: float | int) -> str:
    """Format a numeric monetary value using Indian rupee grouping (INR)."""
    rounded = round(float(amount))
    sign = "-" if rounded < 0 else ""
    digits = str(abs(rounded))
    if len(digits) <= 3:
        return f"₹{sign}{digits} INR"
    last3 = digits[-3:]
    rest = digits[:-3]
    groups = []
    while len(rest) > 2:
        groups.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.insert(0, rest)
    return f"₹{sign}{','.join(groups)},{last3} INR"


def _compute_rf_default_attributions(
    input_df: Any,
    artifacts: LoanModelArtifacts,
) -> dict[str, float]:
    """Compute exact decision-path additive feature contributions toward P(loan_status=1)."""
    estimators = getattr(artifacts.model, "estimators_", None)
    if not estimators:
        return {col: 0.0 for col in FEATURE_ORDER}

    row_vec = input_df.to_numpy(dtype=np.float32)
    contributions = np.zeros(len(FEATURE_ORDER), dtype=np.float64)

    for estimator in estimators:
        tree = estimator.tree_
        path = tree.decision_path(row_vec).indices
        values = tree.value[path, 0]
        totals = np.maximum(values.sum(axis=1), 1e-12)
        default_probs = values[:, 1] / totals

        for idx in range(len(path) - 1):
            feat_idx = int(tree.feature[path[idx]])
            if 0 <= feat_idx < len(FEATURE_ORDER):
                contributions[feat_idx] += float(default_probs[idx + 1] - default_probs[idx])

    contributions /= float(len(estimators))
    return {
        feat: round(float(val), 4)
        for feat, val in zip(FEATURE_ORDER, contributions)
    }


def _format_observed_factor_value(
    feature: str,
    payload: dict[str, Any],
    *,
    risk_score: int | None = None,
    risk_tier: str | None = None,
) -> str:
    val = payload.get(feature)
    if feature == "person_income":
        return format_inr_amount(float(val))
    if feature == "loan_amnt":
        return format_inr_amount(float(val))
    if feature == "loan_percent_income":
        ratio = float(val)
        return f"{ratio:.4f} ({ratio * 100:.1f}% of income)"
    if feature == "loan_grade":
        extra = f" ({risk_tier}, Risk Score {risk_score}/100)" if risk_tier and risk_score is not None else ""
        return f"Grade {val}{extra}"
    if feature == "loan_int_rate":
        return f"{float(val):.2f}% p.a."
    if feature == "person_emp_length":
        return f"{float(val):.1f} years"
    if feature == "cb_person_cred_hist_length":
        return f"{int(val)} years"
    if feature == "person_age":
        return f"{int(val)} years"
    return str(val)


def _short_phrase_for_factor(feature: str, payload: dict[str, Any]) -> str:
    if feature == "loan_percent_income":
        ratio = float(payload["loan_percent_income"]) * 100
        return (
            f"loan-to-income ratio of {ratio:.1f}% "
            f"({format_inr_amount(payload['loan_amnt'])} vs {format_inr_amount(payload['person_income'])})"
        )
    if feature == "loan_grade":
        return f"assigned risk Grade {payload['loan_grade']} ({float(payload['loan_int_rate']):.2f}% rate)"
    if feature == "loan_int_rate":
        return f"assigned interest rate of {float(payload['loan_int_rate']):.2f}% p.a."
    if feature == "person_income":
        return f"verified annual income of {format_inr_amount(payload['person_income'])}"
    if feature == "loan_amnt":
        return f"requested loan amount of {format_inr_amount(payload['loan_amnt'])}"
    if feature == "person_home_ownership":
        return f"home ownership status ({str(payload['person_home_ownership']).upper()})"
    if feature == "person_emp_length":
        return f"employment tenure of {float(payload['person_emp_length']):.1f} years"
    if feature == "cb_person_cred_hist_length":
        return f"credit history length of {int(payload['cb_person_cred_hist_length'])} years"
    if feature == "loan_intent":
        return f"loan purpose ({str(payload['loan_intent']).upper()})"
    if feature == "person_age":
        return f"verified age of {int(payload['person_age'])} years"
    return f"{feature}={payload.get(feature)}"


def _join_clauses(clauses: list[str]) -> str:
    if not clauses:
        return ""
    if len(clauses) == 1:
        return clauses[0]
    if len(clauses) == 2:
        return f"{clauses[0]} and {clauses[1]}"
    return ", ".join(clauses[:-1]) + f", and {clauses[-1]}"


def predict_loan_application(
    payload: dict[str, Any],
    artifacts: LoanModelArtifacts,
) -> dict[str, Any]:
    """Run inference using the trained RandomForest model with corrected non-default mapping.

    In dataset/train.csv, loan_status=0 indicates non-default (lower risk) and loan_status=1
    indicates default (higher risk).
    """
    input_df = prepare_feature_dataframe(payload, artifacts)
    prediction = artifacts.model.predict(input_df)
    class_probs = artifacts.model.predict_proba(input_df)[0]
    approval_probability = float(class_probs[0])
    default_probability = float(class_probs[1])

    raw_class = int(prediction[0])
    if raw_class == 0:
        result = "Loan Approved"
        decision = "Approved"
        status_color = "#10b981"
    else:
        result = "Loan Rejected"
        decision = "Rejected"
        status_color = "#f43f5e"

    return {
        "prediction": result,
        "decision": decision,
        "raw_class": raw_class,
        "approval_probability": approval_probability,
        "default_probability": default_probability,
        "probability_percentage": round(approval_probability * 100, 2),
        "status_color": status_color,
    }


def predict_loan_with_reason(
    payload: dict[str, Any],
    artifacts: LoanModelArtifacts,
    *,
    closing_balance: float | None = None,
    balance_coverage_ratio: float | None = None,
    risk_score: int | None = None,
    risk_tier: str | None = None,
    currency: str = "INR",
) -> dict[str, Any]:
    """Run trained-model inference assuming INR values and synthesize decision-path reasons."""
    input_df = prepare_feature_dataframe(payload, artifacts)
    base_result = predict_loan_application(payload, artifacts)
    attributions = _compute_rf_default_attributions(input_df, artifacts)

    meaningful_features = [f for f in FEATURE_ORDER if f != "id"]
    ranked_factors = sorted(
        meaningful_features,
        key=lambda f: abs(attributions.get(f, 0.0)),
        reverse=True,
    )

    decision = base_result["decision"]
    approval_pct = round(base_result["approval_probability"] * 100, 1)
    rejection_pct = round(base_result["default_probability"] * 100, 1)

    reason_factors: list[dict[str, Any]] = []
    for feat in ranked_factors:
        delta_default = attributions.get(feat, 0.0)
        if abs(delta_default) < 0.005:
            continue
        supports_approval = delta_default < 0
        reason_factors.append(
            {
                "feature": feat,
                "label": _HUMAN_FEATURE_LABELS.get(feat, feat),
                "observed_value": _format_observed_factor_value(
                    feat,
                    payload,
                    risk_score=risk_score,
                    risk_tier=risk_tier,
                ),
                "direction": "supports_approval" if supports_approval else "increases_rejection_risk",
                "direction_label": "Supports Approval" if supports_approval else "Increases Rejection Risk",
                "default_probability_delta": delta_default,
                "summary": _short_phrase_for_factor(feat, payload),
            }
        )

    if decision == "Approved":
        primary = [rf for rf in reason_factors if rf["direction"] == "supports_approval"][:3]
        if not primary:
            primary = reason_factors[:3]
        lead_text = _join_clauses([rf["summary"] for rf in primary])
        reason = (
            f"Predicted Result: Approved ({approval_pct:.1f}% approval confidence vs {rejection_pct:.1f}% default risk). "
            f"Key factors supporting approval: {lead_text}."
        )
        caution = [rf for rf in reason_factors if rf["direction"] == "increases_rejection_risk"]
        if caution:
            reason += f" Primary risk factor monitored: {caution[0]['summary']}."
    else:
        primary = [rf for rf in reason_factors if rf["direction"] == "increases_rejection_risk"][:3]
        if not primary:
            primary = reason_factors[:3]
        lead_text = _join_clauses([rf["summary"] for rf in primary])
        reason = (
            f"Predicted Result: Rejected ({rejection_pct:.1f}% default risk vs {approval_pct:.1f}% approval probability). "
            f"Primary drivers increasing rejection risk: {lead_text}."
        )
        mitigating = [rf for rf in reason_factors if rf["direction"] == "supports_approval"]
        if mitigating:
            reason += f" Partially offset by {mitigating[0]['summary']}."

    if balance_coverage_ratio is not None and closing_balance is not None:
        cov_pct = balance_coverage_ratio * 100
        reason += (
            f" Verified bank closing balance ({format_inr_amount(closing_balance)}) covers "
            f"{cov_pct:.1f}% of the requested loan."
        )

    clean_inputs = {k: payload[k] for k in FEATURE_ORDER if k != "id"}
    clean_inputs["currency"] = currency

    return {
        **base_result,
        "currency": currency,
        "reason": reason,
        "reason_factors": reason_factors[:6],
        "model_inputs": clean_inputs,
    }
