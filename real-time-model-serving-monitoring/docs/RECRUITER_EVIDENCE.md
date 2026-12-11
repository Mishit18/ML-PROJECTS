# Recruiter Evidence

## Project

Governed Credit-Risk Decisioning Platform

## Data provenance

307,511 Home Credit applications and 17.0M linked behavioral records.

## Decisioning upgrade

The deployed estimator remains a calibrated probability-of-default model. The repository now separately demonstrates a versioned prototype policy, named feature-contract validation, PII-safe decision audit metadata, SHA-256 artifact lineage, local LightGBM contribution signals, score-distribution monitoring, SQLite precomputed feature lookup, delayed-label monitoring, fairness assessment, governed promotion gates, and optional API-key protection. This is evidence of system design and testing—not a claim of real lending authorization or regulatory compliance.

## Truth boundary

Real public data; local API load test; no claim of internet-scale production traffic.

## Primary evidence

- `reports/model_card.md`
- `reports/load_benchmark.json`
- `reports/governance_readiness.json`

## One-command verification

```bash
python -m pytest -q
```

This command is the clean reproducibility gate for code and invariants. Expensive training or data-refresh commands remain in the README so verification does not silently trigger a multi-hour run.

## Full evidence reproduction

1. Create the environment from the committed lockfile or dependency specification.
2. Run the data or training command documented in the README when compute and data access permit.
3. Compare regenerated outputs with the primary evidence above.
4. Preserve the exact config, seed, dataset version, and hardware notes with the regenerated report.

A committed report is evidence of a recorded run, not proof that every reviewer has reproduced it independently.
