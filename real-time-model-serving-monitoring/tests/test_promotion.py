from src.ml_monitoring.promotion import promotion_recommendation


def test_promotion_gate_requires_all_evidence_to_pass():
    approved = promotion_recommendation(
        champion_roc_auc=0.77, challenger_roc_auc=0.78, challenger_ece=0.01,
        shadow_requests=200, shadow_disagreement_rate=0.02,
        champion_p95_ms=100, challenger_p95_ms=110, fairness_max_calibration_gap=0.02,
    )
    assert approved["action"] == "eligible_for_human_approval"
    assert approved["automatic_deployment"] is False

    held = promotion_recommendation(
        champion_roc_auc=0.77, challenger_roc_auc=0.70, challenger_ece=0.03,
        shadow_requests=10, shadow_disagreement_rate=0.10,
        champion_p95_ms=100, challenger_p95_ms=150, fairness_max_calibration_gap=0.10,
    )
    assert held["action"] == "hold_candidate"
    assert len(held["reasons"]) == 6
