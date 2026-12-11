from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request

from .audit import append_audit_record, utc_timestamp, verify_audit_chain
from .feature_store import FeatureStoreUnavailable, SQLiteFeatureStore
from .governance import retraining_decision, shadow_model_agreement
from .model import ModelService
from .monitoring import (
    LatencyTracker,
    compute_drift_report,
    compute_score_drift_report,
    validate_feature_vector,
)
from .outcomes import OutcomeStore
from .policy import decide
from .promotion import promotion_recommendation
from .review import find_audit_record, recent_audit_records
from .security import require_api_key, require_reviewer_role
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    DriftRequest,
    DriftResponse,
    DelayedLabelPerformanceResponse,
    DecisionRequest,
    DecisionResponse,
    FeatureContractResponse,
    ModelLineageResponse,
    OutcomeRequest,
    OutcomeResponse,
    HealthResponse,
    LatencyReport,
    PredictionRequest,
    PredictionResponse,
    PromotionRequest,
    PromotionResponse,
    NamedDecisionRequest,
    NamedPredictionRequest,
    RetrainingDecisionResponse,
    ShadowAgreementRequest,
    ShadowAgreementResponse,
    ScoreDriftResponse,
    StoredDecisionResponse,
    ReadinessResponse,
    DecisionReviewResponse,
    OverrideRequest,
    OverrideResponse,
    AuditIntegrityResponse,
)


app = FastAPI(
    title="Governed Credit-Risk Decisioning Platform",
    version="2.7.0",
    description=(
        "Calibrated default-risk inference with versioned prototype decisions, "
        "artifact lineage, explainability signals, feature lookup, fairness assessment, and governed promotion."
    ),
)

model_service = ModelService()
latency_tracker = LatencyTracker()
AUDIT_LOG_PATH = Path(__file__).resolve().parents[2] / "reports" / "decision_audit.jsonl"
FEATURE_STORE_PATH = Path(os.getenv("FEATURE_STORE_PATH", Path(__file__).resolve().parents[2] / "artifacts" / "feature_store.sqlite"))
feature_store = SQLiteFeatureStore(FEATURE_STORE_PATH)
OUTCOME_STORE_PATH = Path(os.getenv("OUTCOME_STORE_PATH", Path(__file__).resolve().parents[2] / "artifacts" / "outcomes.sqlite"))
outcome_store = OutcomeStore(OUTCOME_STORE_PATH)


@app.middleware("http")
async def add_request_correlation_id(request: Request, call_next):
    """Propagate or create a non-sensitive correlation ID for operational tracing."""
    request_id = request.headers.get("X-Request-ID", str(uuid4()))[:128]
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=model_service.model is not None,
        model_version=model_service.model_version,
        feature_count=len(model_service.feature_names),
    )


@app.get("/ready", response_model=ReadinessResponse)
def readiness() -> ReadinessResponse:
    """Readiness validates serving artifacts and reports optional local-store availability."""
    try:
        contract_valid = bool(model_service.feature_contract and model_service.feature_names)
        with sqlite3.connect(outcome_store.database_path) as connection:
            connection.execute("SELECT 1")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"service not ready: {exc}") from exc
    return ReadinessResponse(
        status="ready" if contract_valid else "not_ready",
        model_loaded=model_service.model is not None,
        model_version=model_service.model_version,
        feature_count=len(model_service.feature_names),
        feature_contract_valid=contract_valid,
        feature_store_available=feature_store.available,
        outcome_store_available=True,
    )


@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(require_api_key)])
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        result = model_service.predict(request.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    latency_tracker.record(result.latency_ms)
    return PredictionResponse(**result.__dict__)


@app.post("/predict/named", response_model=PredictionResponse, dependencies=[Depends(require_api_key)])
def predict_named(request: NamedPredictionRequest) -> PredictionResponse:
    try:
        result = model_service.predict_named(request.feature_values)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    latency_tracker.record(result.latency_ms)
    return PredictionResponse(**result.__dict__)


@app.get("/metadata/feature-contract", response_model=FeatureContractResponse, dependencies=[Depends(require_api_key)])
def feature_contract() -> FeatureContractResponse:
    return FeatureContractResponse(
        model_version=model_service.model_version,
        feature_count=len(model_service.feature_names),
        feature_names=model_service.feature_names,
        contract_type="named numeric map; all and only saved feature names are required",
        contract_version=str(model_service.feature_contract["contract_version"]),
        contract_sha256=str(model_service.feature_contract["contract_sha256"]),
        parity_rule=str(model_service.feature_contract["parity_rule"]),
        definitions=list(model_service.feature_contract["definitions"]),
    )


@app.get("/metadata/model-lineage", response_model=ModelLineageResponse, dependencies=[Depends(require_api_key)])
def model_lineage() -> ModelLineageResponse:
    return ModelLineageResponse(**model_service.lineage)


def _decision_response(
    result: object,
    manual_review_required: bool,
    supplied_request_id: str | None,
    prediction_features: list[float],
) -> DecisionResponse:
    prediction = result  # keep endpoint adapters small while preserving one result path
    policy_result = decide(prediction.probability_default, manual_review_required)
    model_signals = model_service.explain(features=prediction_features)
    request_id = supplied_request_id or str(uuid4())
    timestamp = utc_timestamp()
    response = DecisionResponse(
        **prediction.__dict__,
        **policy_result,
        request_id=request_id,
        decision_timestamp=timestamp,
        model_signals=model_signals,
    )
    append_audit_record(
        AUDIT_LOG_PATH,
        {
            "request_id": request_id,
            "timestamp": timestamp,
            "model_version": response.model_version,
            "policy_version": response.policy_version,
            "probability_default": response.probability_default,
            "decision": response.decision,
            "risk_band": response.risk_band,
            "reason_codes": response.reason_codes,
            "policy_thresholds": response.policy_thresholds,
            "passed_rules": response.passed_rules,
            "failed_rules": response.failed_rules,
            "manual_review_required": manual_review_required,
            "model_signals": model_signals,
        },
    )
    outcome_store.record_decision(
        {
            "request_id": request_id,
            "decision_timestamp": timestamp,
            "model_version": response.model_version,
            "policy_version": response.policy_version,
            "probability_default": response.probability_default,
            "decision": response.decision,
        }
    )
    return response


@app.post("/decision", response_model=DecisionResponse, dependencies=[Depends(require_api_key)])
def decision(request: DecisionRequest) -> DecisionResponse:
    try:
        result = model_service.predict(request.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    latency_tracker.record(result.latency_ms)
    return _decision_response(result, request.manual_review_required, request.request_id, request.features)


@app.post("/decision/named", response_model=DecisionResponse, dependencies=[Depends(require_api_key)])
def decision_named(request: NamedDecisionRequest) -> DecisionResponse:
    try:
        features = model_service.vector_from_named_features(request.feature_values)
        result = model_service.predict(features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    latency_tracker.record(result.latency_ms)
    return _decision_response(result, request.manual_review_required, request.request_id, features)


@app.post("/decision/applicant/{applicant_id}", response_model=StoredDecisionResponse, dependencies=[Depends(require_api_key)])
def decision_from_feature_store(applicant_id: int, manual_review_required: bool = False) -> StoredDecisionResponse:
    try:
        snapshot = feature_store.get(applicant_id, str(model_service.feature_contract["contract_sha256"]))
        features = model_service.vector_from_named_features(snapshot["feature_values"])
        result = model_service.predict(features)
    except FeatureStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    latency_tracker.record(result.latency_ms)
    decision = _decision_response(result, manual_review_required, None, features)
    return StoredDecisionResponse(
        **decision.model_dump(),
        feature_version=str(snapshot["feature_version"]),
        feature_snapshot_generated_at=str(snapshot["generated_at"]),
        point_in_time_status=str(snapshot["point_in_time_status"]),
    )


@app.get("/review/decision/{request_id}", response_model=DecisionReviewResponse, dependencies=[Depends(require_api_key)])
def review_decision(request_id: str) -> DecisionReviewResponse:
    """Join a decision audit record to any later outcome for analyst review."""
    record = find_audit_record(AUDIT_LOG_PATH, request_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"no audit record for request_id={request_id}")
    return DecisionReviewResponse(
        request_id=request_id,
        audit_record=record,
        outcome=outcome_store.get_outcome(request_id),
        overrides=outcome_store.get_overrides(request_id),
    )


@app.post("/review/decision/{request_id}/override", response_model=OverrideResponse, dependencies=[Depends(require_api_key), Depends(require_reviewer_role)])
def override_decision(request_id: str, request: OverrideRequest) -> OverrideResponse:
    """Record a justified reviewer override without changing the original model decision."""
    try:
        override = outcome_store.record_override(request_id, request.reviewer_id, request.override_decision, request.justification)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    append_audit_record(AUDIT_LOG_PATH, {"event_type": "human_override", **override})
    return OverrideResponse(**override)


@app.get("/review/recent-decisions", response_model=list[dict[str, object]], dependencies=[Depends(require_api_key)])
def recent_decisions(limit: int = 20) -> list[dict[str, object]]:
    if not 1 <= limit <= 100:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 100")
    return recent_audit_records(AUDIT_LOG_PATH, limit)


@app.get("/review/audit-integrity", response_model=AuditIntegrityResponse, dependencies=[Depends(require_api_key)])
def audit_integrity() -> AuditIntegrityResponse:
    """Verify the local audit hash chain; this endpoint never returns raw records."""
    return AuditIntegrityResponse(**verify_audit_chain(AUDIT_LOG_PATH))


@app.post("/batch_predict", response_model=BatchPredictionResponse, dependencies=[Depends(require_api_key)])
def batch_predict(request: BatchPredictionRequest) -> BatchPredictionResponse:
    predictions = [predict(item) for item in request.items]
    return BatchPredictionResponse(predictions=predictions, count=len(predictions))


@app.post("/monitor/drift", response_model=DriftResponse, dependencies=[Depends(require_api_key)])
def monitor_drift(request: DriftRequest) -> DriftResponse:
    try:
        for row in request.rows:
            validate_feature_vector(row, expected_count=len(model_service.feature_names))
        report = compute_drift_report(
            model_service.baseline_rows,
            request.rows,
            model_service.feature_names,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return DriftResponse(**report)


@app.post("/monitor/score-drift", response_model=ScoreDriftResponse, dependencies=[Depends(require_api_key)])
def monitor_score_drift(request: DriftRequest) -> ScoreDriftResponse:
    try:
        for row in request.rows:
            validate_feature_vector(row, expected_count=len(model_service.feature_names))
        report = compute_score_drift_report(
            model_service.baseline_probabilities,
            model_service.probabilities_for_rows(request.rows),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ScoreDriftResponse(**report)


@app.post("/monitor/outcomes", response_model=OutcomeResponse, dependencies=[Depends(require_api_key)])
def record_outcome(request: OutcomeRequest) -> OutcomeResponse:
    try:
        outcome_store.record_outcome(request.request_id, request.defaulted, request.observed_at)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return OutcomeResponse(request_id=request.request_id, status="recorded")


@app.get("/monitor/delayed-label-performance", response_model=DelayedLabelPerformanceResponse, dependencies=[Depends(require_api_key)])
def delayed_label_performance() -> DelayedLabelPerformanceResponse:
    return DelayedLabelPerformanceResponse(**outcome_store.performance_report(model_service.model_version))


@app.get("/monitor/latency", response_model=LatencyReport, dependencies=[Depends(require_api_key)])
def monitor_latency() -> LatencyReport:
    return LatencyReport(**latency_tracker.report())


@app.post("/monitor/retraining_decision", response_model=RetrainingDecisionResponse, dependencies=[Depends(require_api_key)])
def monitor_retraining_decision(request: DriftRequest) -> RetrainingDecisionResponse:
    try:
        for row in request.rows:
            validate_feature_vector(row, expected_count=len(model_service.feature_names))
        drift = compute_drift_report(model_service.baseline_rows, request.rows, model_service.feature_names)
        decision = retraining_decision(drift, latency_tracker.report())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return RetrainingDecisionResponse(**decision)


@app.post("/monitor/shadow_agreement", response_model=ShadowAgreementResponse, dependencies=[Depends(require_api_key)])
def monitor_shadow_agreement(request: ShadowAgreementRequest) -> ShadowAgreementResponse:
    try:
        report = shadow_model_agreement(
            request.champion_probabilities,
            request.challenger_probabilities,
            tolerance=request.tolerance,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ShadowAgreementResponse(**report)


@app.post("/monitor/promotion-decision", response_model=PromotionResponse, dependencies=[Depends(require_api_key)])
def promotion_decision(request: PromotionRequest) -> PromotionResponse:
    """Assess a candidate; human approval is always required for deployment."""
    return PromotionResponse(**promotion_recommendation(**request.model_dump()))
