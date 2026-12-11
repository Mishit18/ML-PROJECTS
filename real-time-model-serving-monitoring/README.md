# Governed Credit-Risk Decisioning Platform

Production-style FastAPI service for a calibrated LightGBM probability-of-default model trained on the public Home Credit Default Risk dataset. The project connects real-data feature engineering, held-out model evaluation, artifact versioning, feature-contract validation, a separate versioned prototype policy, decision auditing, latency telemetry, PSI drift detection, shadow evaluation, and retraining governance.

## Verified Evidence

| Item | Result |
|---|---:|
| Applications | 307,511 |
| Aggregated bureau, prior-application, and installment records | 16,992,043 |
| Numeric deployment features | 51 |
| Held-out test applications | 46,127 |
| Calibrated ROC-AUC | 0.7775 |
| KS statistic | 0.4120 |
| Expected calibration error, 10 bins | 0.0025 |
| Automated tests | 40 passing |

The split is stratified into training, calibration, and test partitions. Isotonic calibration is fitted only on the validation partition. `CODE_GENDER` is retained for offline fairness analysis in the source project but excluded from deployment features.

## Capabilities

- `POST /predict` and `POST /batch_predict` for calibrated default-risk inference.
- `POST /predict/named` validates a named feature map, rejecting missing or unexpected names before ordering it for the model.
- `POST /decision` and `POST /decision/named` apply a versioned **prototype** policy after prediction and create a PII-safe audit record.
- `POST /review/decision/{request_id}/override` records a reviewer identity, explicit override decision and justification without mutating the original model decision. Set `CREDIT_REVIEWER_API_KEY` to restrict this endpoint separately from scoring access.
- `POST /decision/applicant/{applicant_id}` retrieves a versioned precomputed feature snapshot from SQLite, then scores and decides without recomputing history during the request.
- `GET /metadata/feature-contract` exposes the saved feature names and exact order required by the deployed artifact.
- `GET /metadata/model-lineage` returns SHA-256 identities for the loaded model, calibrator and metadata artifacts.
- `GET /health` for liveness and `GET /ready` for artifact validation plus local-store availability.
- `POST /monitor/drift` for per-feature PSI against 2,000 sampled training rows.
- `POST /monitor/score-drift` monitors calibrated prediction-distribution PSI and a two-sample KS distance.
- `POST /monitor/outcomes` records a delayed default/non-default label against a prior request ID.
- `GET /monitor/delayed-label-performance` reports mature-label default rate, mean PD, Brier score and calibration gap.
- `POST /monitor/promotion-decision` evaluates candidate ranking, calibration, shadow, latency and fairness evidence; it never deploys automatically.
- `GET /monitor/latency` for average, p50, p95, and maximum inference latency.
- `GET /review/decision/{request_id}` joins PII-safe decision-audit metadata to a later matured outcome; `GET /review/recent-decisions` gives a bounded local review queue.
- `GET /review/audit-integrity` verifies the decision-audit hash chain without returning raw records.
- `POST /monitor/shadow_agreement` for champion/challenger probability comparison.
- `POST /monitor/retraining_decision` for evidence-based monitoring actions.
- Structured prediction logs, Pydantic validation, Docker packaging, and pytest coverage.

## Decisioning Boundary

The model estimates a calibrated probability of default. The policy engine is intentionally separate and maps that probability to `approve`, `manual_review`, or `decline` using versioned demonstration thresholds (`0.10` and `0.25`) and a manual-review override. These values are **not** lending policy or a recommendation for a real institution.

The named endpoints are the safer integration path: callers must provide all and only the saved feature names, and the service performs the ordering internally. The positional endpoints remain for backwards compatibility with the original 51-feature contract.

Decision audit records store a request ID, timestamp, model version, policy version, probability, decision and reason code. They deliberately do not store the raw feature vector.

The policy response additionally records its demonstration thresholds plus passed and failed deterministic rules. This makes a decision reproducible at the policy layer without implying that its thresholds are approved lending policy. An override is a new, separately attributed event—not a replacement for the original score or decision.

Every response also returns an `X-Request-ID` correlation header (propagated from the caller when supplied, otherwise generated). This lets an operator relate API activity to the PII-safe audit record and matured outcome. New audit records are SHA-256 hash-chained; `/review/audit-integrity` detects altered, deleted-chain, or malformed records. The local JSONL audit and SQLite stores are still demonstration components—not a managed immutable audit store with multi-writer coordination, retention controls and access logging.

Decision responses also include the three strongest LightGBM local contribution signals. They are diagnostic TreeSHAP-style model signals on the raw score scale; they are not legally sufficient adverse-action reasons and must not be presented as regulatory explanations.

## Monitoring and lineage upgrade

Feature PSI answers whether input distributions changed. Score drift adds two downstream proxy signals before labels mature:

- **Prediction PSI**: whether the calibrated default-probability distribution changed.
- **Two-sample KS distance**: the largest separation between baseline and current score CDFs.

Artifact lineage returns SHA-256 hashes for each loaded artifact, making it possible to identify exactly which model, calibrator and metadata bundle produced a decision. The generated training metadata also records the SHA-256 of the exact source archive, while the local registry records the project-scoped source commit, approval state and deployment-transition history. This remains local lineage rather than a managed enterprise registry.

## Feature parity and policy analysis upgrade

The service exposes a versioned feature contract containing feature source, definition, type, missing-value policy, freshness requirement and point-in-time rule. Training writes the same `artifacts/feature_contract.json` used by serving. The named online endpoint accepts all and only these feature names and orders them internally; tests verify that a changed order is rejected.

Training also produces a policy-frontier report over held-out calibrated probabilities. It compares approval rate, modeled expected default loss and modeled decline opportunity cost across thresholds. Its LGD (`45%`) and opportunity-cost (`2%`) parameters are explicit assumptions, not observed profit or institutional policy.

## Online feature lookup and security upgrade

`scripts/backfill_feature_store.py` builds a local SQLite store of precomputed applicant-level features. Each row is keyed by applicant ID and feature-contract hash, so a snapshot from a different feature version cannot silently reach the model. This is a realistic local feature-store pattern: historical records are aggregated offline, and online inference performs a low-latency lookup instead of reprocessing historical tables.

```bash
python scripts/backfill_feature_store.py --archive /path/to/home-credit-default-risk.zip
```

The public competition data lacks a clean absolute application timestamp. Backfilled records therefore carry `not_verifiable_from_public_data_no_absolute_application_timestamp`; this prevents a false claim of fully verified point-in-time correctness.

Set `CREDIT_API_KEY` in the deployment environment to protect every scoring, decision, metadata and monitoring endpoint. Send the value in the `X-API-Key` header. When no key is set, the service remains open for local development and tests; this is intentional, not a production default.

The container is a serving image: it runs as a non-root user and does **not** train a model while building. Training is a separate offline workflow, so the model artifacts must be created and verified before image build. This separation avoids silently turning a deployment build into an untracked training run.

## Local model registry workflow

`scripts/register_current_model.py` records hashes for the current model, calibrator and metadata bundle, along with the feature-contract hash and current Git commit. `src/ml_monitoring/registry.py` supports only explicit transitions:

```text
registered → human_approved → shadow → canary → champion
                                  └──────────→ rejected
champion → rolled_back
```

Each registry event is hash-chained. Promotion requires an explicit prior approval and canary transition; it cannot be caused by a drift alert. This is a portable local workflow, not a hosted model registry or a deployment orchestrator.

```bash
python scripts/register_current_model.py --model-id home-credit-lgbm-v1
```

## Delayed-label monitoring

At decision time, the service persists only request ID, timestamp, model/policy version, calibrated PD and decision in a local SQLite outcomes store. When a repayment/default label matures, submit it with the original request ID. The service then reports mature-label default rate, average predicted PD, Brier score and calibration gap for the active model version.

This is important in credit risk because labels arrive after a delay: input and score drift are early warning signals, while matured outcomes reveal whether calibration is actually degrading. The demonstration stores no raw feature vectors in the outcome store.

## Fairness assessment and governed promotion

`scripts/evaluate_fairness.py` produces an offline public-data segment report for gender and income bands. It reports group size, observed default rate, mean PD, calibration gap, approval rate, false-positive rate and false-negative rate. The protected attribute is excluded from model features. This is a model-risk assessment aid—not a legal fairness or regulatory-compliance determination.

`/monitor/promotion-decision` is the final gate before a candidate could be considered for human approval. It holds a candidate when any of the following fails: ranking tolerance, calibration, minimum shadow sample size, shadow disagreement, p95 latency growth, or maximum segment calibration gap. A passing candidate is only `eligible_for_human_approval`; the endpoint never deploys it.

## Reproduce

The official Kaggle archive is intentionally not committed. Accept the Home Credit competition rules and download `home-credit-default-risk.zip`, then run:

```bash
pip install -r requirements.txt
python scripts/train_model.py --archive /path/to/home-credit-default-risk.zip
python -m pytest -q
uvicorn src.ml_monitoring.app:app --host 0.0.0.0 --port 8000
```

In another shell:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/sample_request.json

python scripts/benchmark_api.py --requests 500 --concurrency 16 --warmup 25
```

The benchmark writes `reports/load_benchmark.json`. Results are local-machine measurements, not a cloud SLO.

Latest local run on a single Uvicorn process (`500` requests, concurrency `16`): **500/500 successful**, **198.04 requests/second**, **79.61 ms p50**, **105.20 ms p95**, and **0% errors**.

## Artifacts

- `artifacts/model.joblib`: LightGBM deployment model.
- `artifacts/calibrator.joblib`: validation-only isotonic calibrator.
- `artifacts/model_metadata.json`: version, feature contract, split sizes, and test metrics.
- `artifacts/baseline_stats.json`: drift baseline and training medians.
- `artifacts/feature_contract.json`: versioned feature definitions and offline/online parity contract, produced during training.
- `artifacts/feature_store.sqlite`: optional local online feature lookup generated by the backfill script; not committed.
- `artifacts/outcomes.sqlite`: local delayed-label performance store generated at runtime; not committed.
- `reports/model_card.md`: intended use, evaluation, governance, and limitations.
- `examples/sample_request.json`: request matching the 51-feature contract.
- `reports/decision_audit.jsonl`: append-only, PII-safe prototype decision audit metadata; generated at runtime and not committed.
- `reports/policy_frontier.json`: threshold frontier under explicit modeled-cost assumptions, produced during training.
- `reports/fairness_report.json`: documented public-data segment assessment, produced by `scripts/evaluate_fairness.py` when source data is available.

See [artifact status and reproduction](docs/ARTIFACT_STATUS.md) for which
artifacts are currently materialized, which require the official Kaggle archive,
and the exact commands to generate them. The monorepo-root CI workflow has
verified the Docker image and `/ready`; the image context uses a strict
allow-list so raw source data and local SQLite stores are excluded.

## Claim Boundary

This is a reproducible public-data engineering demonstration, not a live lending system. It does not make autonomous credit decisions, establish a production SLO, or claim institutional policy validation.
