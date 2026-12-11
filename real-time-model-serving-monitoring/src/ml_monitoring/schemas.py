from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    features: list[float] = Field(..., min_length=1)

    @field_validator("features")
    @classmethod
    def validate_numeric_features(cls, values: list[float]) -> list[float]:
        for value in values:
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError("features must not contain NaN or infinity")
        return values


class NamedPredictionRequest(BaseModel):
    feature_values: dict[str, float] = Field(..., min_length=1)

    @field_validator("feature_values")
    @classmethod
    def validate_named_numeric_features(cls, values: dict[str, float]) -> dict[str, float]:
        for name, value in values.items():
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError(f"feature {name} must not contain NaN or infinity")
        return values


class BatchPredictionRequest(BaseModel):
    items: list[PredictionRequest] = Field(..., min_length=1, max_length=1000)


class DecisionRequest(PredictionRequest):
    manual_review_required: bool = False
    request_id: str | None = Field(default=None, max_length=128)


class NamedDecisionRequest(NamedPredictionRequest):
    manual_review_required: bool = False
    request_id: str | None = Field(default=None, max_length=128)


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability_default: float
    probability_non_default: float
    model_version: str
    latency_ms: float


class ModelSignal(BaseModel):
    feature: str
    contribution: float
    direction: str


class DecisionResponse(PredictionResponse):
    decision: str
    risk_band: str
    reason_codes: list[str]
    policy_version: str
    request_id: str
    decision_timestamp: str
    model_signals: list[ModelSignal]
    policy_thresholds: dict[str, float]
    passed_rules: list[str]
    failed_rules: list[str]


class FeatureContractResponse(BaseModel):
    model_version: str
    feature_count: int
    feature_names: list[str]
    contract_type: str
    contract_version: str
    contract_sha256: str
    parity_rule: str
    definitions: list[dict[str, str]]


class ModelLineageResponse(BaseModel):
    model_version: str
    feature_count: int
    artifact_sha256: dict[str, str]
    lineage_scope: str


class StoredDecisionResponse(DecisionResponse):
    feature_version: str
    feature_snapshot_generated_at: str
    point_in_time_status: str


class OutcomeRequest(BaseModel):
    request_id: str = Field(..., min_length=1, max_length=128)
    defaulted: bool
    observed_at: str | None = Field(default=None, max_length=64)


class OutcomeResponse(BaseModel):
    request_id: str
    status: str


class DelayedLabelPerformanceResponse(BaseModel):
    matured_outcomes: int
    observed_default_rate: float | None
    mean_predicted_default_probability: float | None
    brier_score: float | None
    calibration_gap: float | None


class PromotionRequest(BaseModel):
    champion_roc_auc: float = Field(..., ge=0, le=1)
    challenger_roc_auc: float = Field(..., ge=0, le=1)
    challenger_ece: float = Field(..., ge=0, le=1)
    shadow_requests: int = Field(..., ge=0)
    shadow_disagreement_rate: float = Field(..., ge=0, le=1)
    champion_p95_ms: float = Field(..., ge=0)
    challenger_p95_ms: float = Field(..., ge=0)
    fairness_max_calibration_gap: float = Field(..., ge=0, le=1)


class PromotionResponse(BaseModel):
    action: str
    reasons: list[str]
    auc_delta: float
    p95_latency_growth: float
    automatic_deployment: bool


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int


class DriftRequest(BaseModel):
    rows: list[list[float]] = Field(..., min_length=1, max_length=5000)


class DriftFeatureReport(BaseModel):
    feature: str
    psi: float
    status: str


class DriftResponse(BaseModel):
    rows_checked: int
    drifted_features: int
    max_psi: float
    status: str
    features: list[DriftFeatureReport]


class ScoreDriftResponse(BaseModel):
    rows_checked: int
    baseline_mean_probability: float
    current_mean_probability: float
    psi: float
    ks_distance: float
    status: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    feature_count: int


class ReadinessResponse(HealthResponse):
    feature_contract_valid: bool
    feature_store_available: bool
    outcome_store_available: bool


class LatencyReport(BaseModel):
    request_count: int
    samples_retained: int
    avg_ms: float | None
    p50_ms: float | None
    p95_ms: float | None
    max_ms: float | None


class DecisionReviewResponse(BaseModel):
    request_id: str
    audit_record: dict[str, Any]
    outcome: dict[str, Any] | None
    overrides: list[dict[str, Any]]


class OverrideRequest(BaseModel):
    reviewer_id: str = Field(..., min_length=2, max_length=128)
    override_decision: Literal["approve", "decline", "manual_review", "additional_information_required"]
    justification: str = Field(..., min_length=10, max_length=1000)


class OverrideResponse(BaseModel):
    override_id: int
    request_id: str
    reviewer_id: str
    override_decision: str
    justification: str
    overridden_at: str


class AuditIntegrityResponse(BaseModel):
    status: str
    records_checked: int
    hash_chained_records: int
    invalid_line: int | None


class RetrainingDecisionResponse(BaseModel):
    action: str
    reasons: list[str]
    severe_features: list[str]
    moderate_features: list[str]
    drifted_feature_share: float
    request_count: int


class ShadowAgreementRequest(BaseModel):
    champion_probabilities: list[float] = Field(..., min_length=1, max_length=5000)
    challenger_probabilities: list[float] = Field(..., min_length=1, max_length=5000)
    tolerance: float = Field(0.10, gt=0, le=1)


class ShadowAgreementResponse(BaseModel):
    rows_compared: int
    mean_abs_probability_delta: float
    max_abs_probability_delta: float
    disagreement_rate: float
    verdict: str


class ErrorResponse(BaseModel):
    detail: str | dict[str, Any]
