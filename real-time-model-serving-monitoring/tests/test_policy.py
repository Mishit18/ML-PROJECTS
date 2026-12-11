from src.ml_monitoring.policy import DecisionPolicy, decide, risk_band


def test_policy_routes_probability_to_expected_decision():
    assert decide(0.05)["decision"] == "approve"
    assert decide(0.15)["decision"] == "manual_review"
    assert decide(0.30)["decision"] == "decline"


def test_manual_flag_overrides_probability_policy():
    outcome = decide(0.01, manual_review_required=True)
    assert outcome["decision"] == "manual_review"
    assert outcome["reason_codes"] == ["manual_review_flag"]
    assert outcome["failed_rules"] == ["automated_decision_allowed"]


def test_policy_emits_rule_evidence_and_thresholds():
    outcome = decide(0.05)
    assert outcome["passed_rules"] == ["automated_decision_allowed", "approve_probability_threshold"]
    assert outcome["policy_thresholds"]["approve_max_probability"] == 0.10


def test_risk_bands_match_policy_boundaries():
    assert risk_band(0.10) == "low"
    assert risk_band(0.11) == "medium"
    assert risk_band(0.26) == "high"
    assert DecisionPolicy().version == "prototype-policy-v1"
