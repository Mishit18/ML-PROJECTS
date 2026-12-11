"""Versioned, deterministic decision policy for the demonstration service.

The policy is deliberately separate from the probability-of-default model.  Its
thresholds are illustrative engineering defaults, not a real lending policy.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionPolicy:
    version: str = "prototype-policy-v1"
    approve_max_probability: float = 0.10
    review_max_probability: float = 0.25


def risk_band(probability_default: float) -> str:
    if probability_default <= 0.10:
        return "low"
    if probability_default <= 0.25:
        return "medium"
    return "high"


def decide(
    probability_default: float,
    manual_review_required: bool = False,
    policy: DecisionPolicy = DecisionPolicy(),
) -> dict[str, object]:
    """Return an auditable prototype decision without changing model output."""
    band = risk_band(probability_default)
    thresholds = {"approve_max_probability": policy.approve_max_probability, "review_max_probability": policy.review_max_probability}
    passed_rules: list[str] = []
    failed_rules: list[str] = []
    if manual_review_required:
        decision = "manual_review"
        reasons = ["manual_review_flag"]
        failed_rules.append("automated_decision_allowed")
    elif probability_default <= policy.approve_max_probability:
        decision = "approve"
        reasons = ["low_calibrated_default_risk"]
        passed_rules.extend(["automated_decision_allowed", "approve_probability_threshold"])
    elif probability_default <= policy.review_max_probability:
        decision = "manual_review"
        reasons = ["medium_calibrated_default_risk"]
        passed_rules.append("automated_decision_allowed")
        failed_rules.append("approve_probability_threshold")
    else:
        decision = "decline"
        reasons = ["high_calibrated_default_risk"]
        passed_rules.append("automated_decision_allowed")
        failed_rules.extend(["approve_probability_threshold", "manual_review_probability_threshold"])

    return {
        "decision": decision,
        "risk_band": band,
        "reason_codes": reasons,
        "policy_version": policy.version,
        "policy_thresholds": thresholds,
        "passed_rules": passed_rules,
        "failed_rules": failed_rules,
    }
