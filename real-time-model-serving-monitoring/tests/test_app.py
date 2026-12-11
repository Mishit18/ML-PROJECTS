from fastapi.testclient import TestClient

import src.ml_monitoring.app as app_module
from src.ml_monitoring.app import app, model_service
from src.ml_monitoring.feature_store import SQLiteFeatureStore
from src.ml_monitoring.outcomes import OutcomeStore


client = TestClient(app)


def sample_features():
    return model_service.baseline_rows[0]


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["feature_count"] >= 50


def test_readiness_endpoint_reports_artifact_and_store_state():
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["feature_contract_valid"] is True
    assert body["outcome_store_available"] is True


def test_predict_endpoint():
    response = client.post("/predict", json={"features": sample_features()})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"default", "non_default"}
    assert 0 <= body["probability_default"] <= 1
    assert body["latency_ms"] >= 0


def test_api_key_is_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("CREDIT_API_KEY", "test-key")
    response = client.post("/predict", json={"features": sample_features()})
    assert response.status_code == 401
    response = client.post(
        "/predict", json={"features": sample_features()}, headers={"X-API-Key": "test-key"}
    )
    assert response.status_code == 200


def test_predict_rejects_wrong_feature_count():
    response = client.post("/predict", json={"features": [1.0, 2.0]})
    assert response.status_code == 422


def test_named_prediction_requires_exact_feature_schema():
    feature_values = dict(zip(model_service.feature_names, sample_features()))
    response = client.post("/predict/named", json={"feature_values": feature_values})
    assert response.status_code == 200
    del feature_values[model_service.feature_names[0]]
    response = client.post("/predict/named", json={"feature_values": feature_values})
    assert response.status_code == 422
    assert "missing feature names" in response.json()["detail"]


def test_feature_contract_endpoint_exposes_saved_order():
    response = client.get("/metadata/feature-contract")
    assert response.status_code == 200
    body = response.json()
    assert body["feature_names"] == model_service.feature_names
    assert body["feature_count"] == len(model_service.feature_names)
    assert body["contract_version"] == "home-credit-feature-contract-v1"
    assert len(body["contract_sha256"]) == 64
    assert len(body["definitions"]) == len(model_service.feature_names)


def test_model_lineage_has_stable_artifact_hashes():
    response = client.get("/metadata/model-lineage")
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == model_service.model_version
    assert len(body["artifact_sha256"]["model"]) == 64
    assert len(body["artifact_sha256"]["metadata"]) == 64


def test_decision_endpoint_has_policy_and_audit_identifiers():
    response = client.post(
        "/decision",
        json={
            "features": sample_features(),
            "manual_review_required": True,
            "request_id": "test-request-001",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "manual_review"
    assert body["reason_codes"] == ["manual_review_flag"]
    assert body["policy_version"] == "prototype-policy-v1"
    assert body["request_id"] == "test-request-001"
    assert len(body["model_signals"]) == 3
    assert {item["direction"] for item in body["model_signals"]} <= {
        "increases_raw_default_risk",
        "decreases_raw_default_risk",
    }


def test_named_decision_rejects_unexpected_feature_name():
    feature_values = dict(zip(model_service.feature_names, sample_features()))
    feature_values["not_a_model_feature"] = 1.0
    response = client.post("/decision/named", json={"feature_values": feature_values})
    assert response.status_code == 422
    assert "unexpected feature names" in response.json()["detail"]


def test_feature_store_decision_uses_versioned_snapshot(monkeypatch, tmp_path):
    store = SQLiteFeatureStore(tmp_path / "feature_store.sqlite")
    values = dict(zip(model_service.feature_names, sample_features()))
    store.upsert_many(
        [(123456, values)],
        model_service.feature_contract["contract_sha256"],
        model_service.feature_contract["contract_version"],
        "not_verifiable_from_public_data_no_absolute_application_timestamp",
    )
    monkeypatch.setattr(app_module, "feature_store", store)
    response = client.post("/decision/applicant/123456")
    assert response.status_code == 200
    body = response.json()
    assert body["feature_version"] == "home-credit-feature-contract-v1"
    assert body["point_in_time_status"].startswith("not_verifiable")


def test_score_drift_endpoint_reports_model_output_distribution():
    response = client.post("/monitor/score-drift", json={"rows": model_service.baseline_rows[:10]})
    assert response.status_code == 200
    body = response.json()
    assert body["rows_checked"] == 10
    assert 0 <= body["baseline_mean_probability"] <= 1
    assert 0 <= body["current_mean_probability"] <= 1
    assert 0 <= body["ks_distance"] <= 1


def test_delayed_label_monitoring_joins_outcome_to_decision(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "outcome_store", OutcomeStore(tmp_path / "outcomes.sqlite"))
    decision = client.post(
        "/decision",
        json={"features": sample_features(), "request_id": "outcome-test-001"},
    )
    assert decision.status_code == 200
    outcome = client.post("/monitor/outcomes", json={"request_id": "outcome-test-001", "defaulted": False})
    assert outcome.status_code == 200
    report = client.get("/monitor/delayed-label-performance")
    assert report.status_code == 200
    assert report.json()["matured_outcomes"] == 1


def test_decision_review_joins_audit_trail_to_matured_outcome(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "AUDIT_LOG_PATH", tmp_path / "audit.jsonl")
    monkeypatch.setattr(app_module, "outcome_store", OutcomeStore(tmp_path / "outcomes.sqlite"))
    request_id = "review-test-001"
    assert client.post("/decision", json={"features": sample_features(), "request_id": request_id}).status_code == 200
    assert client.post("/monitor/outcomes", json={"request_id": request_id, "defaulted": True}).status_code == 200
    review = client.get(f"/review/decision/{request_id}")
    assert review.status_code == 200
    body = review.json()
    assert body["audit_record"]["request_id"] == request_id
    assert body["outcome"]["defaulted"] is True
    assert "model_signals" in body["audit_record"]

    override = client.post(
        f"/review/decision/{request_id}/override",
        json={
            "reviewer_id": "reviewer-1",
            "override_decision": "additional_information_required",
            "justification": "Income documentation must be reviewed before a final decision.",
        },
    )
    assert override.status_code == 200
    reviewed = client.get(f"/review/decision/{request_id}")
    assert reviewed.json()["overrides"][0]["reviewer_id"] == "reviewer-1"

    integrity = client.get("/review/audit-integrity")
    assert integrity.status_code == 200
    assert integrity.json()["status"] == "valid"
    assert integrity.json()["hash_chained_records"] == 2


def test_correlation_id_is_propagated():
    response = client.get("/health", headers={"X-Request-ID": "trace-123"})
    assert response.headers["X-Request-ID"] == "trace-123"


def test_promotion_gate_endpoint_never_auto_deploys():
    response = client.post(
        "/monitor/promotion-decision",
        json={
            "champion_roc_auc": 0.77,
            "challenger_roc_auc": 0.78,
            "challenger_ece": 0.01,
            "shadow_requests": 200,
            "shadow_disagreement_rate": 0.02,
            "champion_p95_ms": 100,
            "challenger_p95_ms": 110,
            "fairness_max_calibration_gap": 0.02,
        },
    )
    assert response.status_code == 200
    assert response.json()["action"] == "eligible_for_human_approval"
    assert response.json()["automatic_deployment"] is False


def test_batch_predict_endpoint():
    response = client.post(
        "/batch_predict",
        json={"items": [{"features": sample_features()}, {"features": sample_features()}]},
    )
    assert response.status_code == 200
    assert response.json()["count"] == 2


def test_drift_endpoint():
    rows = model_service.baseline_rows[:10]
    response = client.post("/monitor/drift", json={"rows": rows})
    assert response.status_code == 200
    body = response.json()
    assert body["rows_checked"] == 10
    assert len(body["features"]) == len(model_service.feature_names)


def test_retraining_decision_endpoint():
    rows = model_service.baseline_rows[:10]
    response = client.post("/monitor/retraining_decision", json={"rows": rows})
    assert response.status_code == 200
    assert response.json()["action"] in {"monitor", "collect_more_traffic", "retrain_candidate"}


def test_shadow_agreement_endpoint():
    response = client.post(
        "/monitor/shadow_agreement",
        json={
            "champion_probabilities": [0.1, 0.2, 0.8],
            "challenger_probabilities": [0.12, 0.18, 0.77],
            "tolerance": 0.1,
        },
    )
    assert response.status_code == 200
    assert response.json()["verdict"] == "safe_shadow"
