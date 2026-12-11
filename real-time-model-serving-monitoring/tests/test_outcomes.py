from src.ml_monitoring.outcomes import OutcomeStore


def test_outcome_store_joins_delayed_labels_to_prediction_metadata(tmp_path):
    store = OutcomeStore(tmp_path / "outcomes.sqlite")
    store.record_decision(
        {
            "request_id": "decision-1",
            "decision_timestamp": "2026-01-01T00:00:00Z",
            "model_version": "model-v1",
            "policy_version": "policy-v1",
            "probability_default": 0.20,
            "decision": "approve",
        }
    )
    store.record_outcome("decision-1", defaulted=False)
    report = store.performance_report("model-v1")
    assert report["matured_outcomes"] == 1
    assert report["observed_default_rate"] == 0.0
    assert report["brier_score"] == 0.04
    try:
        store.record_outcome("unknown", defaulted=True)
    except KeyError:
        pass
    else:
        raise AssertionError("outcomes must be tied to a scored decision")
