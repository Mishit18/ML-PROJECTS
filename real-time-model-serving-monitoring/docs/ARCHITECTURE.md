# Architecture

```mermaid
flowchart LR
    N0["Home Credit tables"] --> N1["Leakage-safe applicant features"]
    N1 --> N2["Versioned feature contract + point-in-time rules"]
    N2 --> N2A["SQLite precomputed feature snapshots"]
    N2A --> N3["Calibrated LightGBM + local signals"]
    N3 --> N4["Versioned prototype policy"]
    N4 --> N5["Decision + PII-safe audit metadata + correlation ID + hash chain"]
    N5 --> N6["Decision review + delayed outcomes + mature-label performance"]
    N3 --> N7["Input PSI + score drift + lineage"]
    N6 --> N7
    N7 --> N8["Fairness assessment + promotion gate"]
```

## Online request paths

`POST /predict` preserves the original positional 51-number interface. For a safer integration, `POST /predict/named` requires every saved feature name exactly once and constructs the ordered vector inside the service. This prevents a caller from silently placing income into the credit-amount position.

`POST /decision` and `POST /decision/named` call the same calibrated model but apply a separate, versioned prototype policy afterward. The policy is deterministic and auditable; it does not retrain or alter the model. It returns `approve`, `manual_review`, or `decline` plus a risk band and reason code. Thresholds are demonstration values, not lending policy.

The decision audit log intentionally records only request and decision metadata. It does not persist raw feature vectors.

## Model risk controls added in v2.1

- **Artifact lineage:** SHA-256 hashes identify the exact model, calibrator and metadata files loaded by the service.
- **Local model signals:** the decision API returns the strongest LightGBM raw-score contributions for diagnostic analysis. These are not adverse-action explanations.
- **Score-distribution monitoring:** calibrated predictions from incoming traffic are compared with the baseline score distribution using PSI and a two-sample KS distance. This is a leading proxy signal while true default labels are delayed.
- **Feature parity:** a deterministic contract records name, source, missing-value policy, freshness and point-in-time rule for every served feature. Training writes this contract and named serving validates it.
- **Policy frontier:** offline cost analysis evaluates candidate PD thresholds under explicit LGD and opportunity-cost assumptions; it is not used as a real lending policy.
- **Online feature lookup:** a local SQLite store is keyed by applicant ID and feature-contract hash. It demonstrates precomputation and version-safe online lookup; the public-data timestamp limitation is retained in every snapshot.
- **Optional endpoint protection:** setting `CREDIT_API_KEY` requires a constant-time compared `X-API-Key` header for all non-health endpoints.
- **Delayed-label monitoring:** decision metadata joins later outcomes through a request ID, producing mature-label Brier score and calibration-gap reports without storing raw feature vectors.
- **Fairness and promotion:** offline segment reports feed a candidate-promotion gate alongside ranking, calibration, shadow and latency evidence. The gate only returns a human-review recommendation.
- **Operational safety:** `/health` is a liveness check; `/ready` verifies loaded serving artifacts and reports local state-store availability. Latency telemetry retains a bounded 10,000-request rolling window rather than growing indefinitely. The Docker image serves prebuilt artifacts as a non-root user and never trains during image build.
- **Analyst review:** `GET /review/decision/{request_id}` retrieves metadata-only audit evidence and any matured outcome for a decision. It deliberately cannot retrieve the raw feature vector.
- **Tamper evidence:** every new local audit record carries the preceding record hash and its own SHA-256 hash. `/review/audit-integrity` validates the chain. This detects changes in the local log but is not an immutable, multi-writer production ledger.

## Claim boundary

Real public data; local API load test; no claim of internet-scale production traffic, real lending policy, or regulated deployment.
