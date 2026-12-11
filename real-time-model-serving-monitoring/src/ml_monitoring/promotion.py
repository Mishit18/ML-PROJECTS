"""Evidence-based candidate promotion gate; it never deploys automatically."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PromotionRule:
    max_auc_regression: float = 0.005
    max_ece: float = 0.02
    max_shadow_disagreement_rate: float = 0.05
    max_p95_latency_growth: float = 0.20
    max_fairness_calibration_gap: float = 0.05
    min_shadow_requests: int = 100


def promotion_recommendation(
    champion_roc_auc: float,
    challenger_roc_auc: float,
    challenger_ece: float,
    shadow_requests: int,
    shadow_disagreement_rate: float,
    champion_p95_ms: float,
    challenger_p95_ms: float,
    fairness_max_calibration_gap: float,
    rule: PromotionRule = PromotionRule(),
) -> dict[str, object]:
    reasons: list[str] = []
    if challenger_roc_auc < champion_roc_auc - rule.max_auc_regression:
        reasons.append("ranking_regression")
    if challenger_ece > rule.max_ece:
        reasons.append("calibration_breach")
    if shadow_requests < rule.min_shadow_requests:
        reasons.append("insufficient_shadow_evidence")
    if shadow_disagreement_rate > rule.max_shadow_disagreement_rate:
        reasons.append("shadow_disagreement_breach")
    baseline = max(champion_p95_ms, 1e-9)
    latency_growth = (challenger_p95_ms - champion_p95_ms) / baseline
    if latency_growth > rule.max_p95_latency_growth:
        reasons.append("latency_growth_breach")
    if fairness_max_calibration_gap > rule.max_fairness_calibration_gap:
        reasons.append("fairness_calibration_gap_breach")
    return {
        "action": "hold_candidate" if reasons else "eligible_for_human_approval",
        "reasons": reasons,
        "auc_delta": round(challenger_roc_auc - champion_roc_auc, 6),
        "p95_latency_growth": round(latency_growth, 6),
        "automatic_deployment": False,
    }
