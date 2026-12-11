# Governed decisioning workflow

This repository is an educational, public-data decision-support demonstration. It is not an autonomous lending system and the policy thresholds are not institutional lending policy.

## Decision lifecycle

1. The calibrated model produces probability of default.
2. The separate deterministic policy emits `approve`, `manual_review`, or `decline`, plus the exact prototype thresholds and rules that passed or failed.
3. The service writes metadata-only audit evidence; raw feature vectors are not stored in the audit log.
4. A reviewer may create a new override event using `POST /review/decision/{request_id}/override`. The reviewer must provide an ID and a meaningful justification. The original model score and policy decision remain unchanged.
5. A later default outcome can be attached by request ID and is visible in the review API.

## Reviewer access boundary

When `CREDIT_REVIEWER_API_KEY` is configured, the override endpoint requires a matching `X-Reviewer-Key`. This is deliberately a small local demonstration of a separate reviewer permission. Production authorization needs a managed identity provider, role claims, revocation and access audits.

## Candidate lifecycle

The local hash-chained registry records artifact hashes and explicit state transitions. A candidate cannot move directly from registration to canary or champion:

```text
registered → human_approved → shadow → canary → champion
```

It may instead be rejected at any pre-champion stage. A champion may be marked `rolled_back`. Registry state is governance evidence only; the service does not switch models automatically.
