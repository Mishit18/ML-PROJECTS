# Artifact-status and reproduction guide

## Materialized in the repository

- `artifacts/model.joblib`: saved LightGBM model.
- `artifacts/calibrator.joblib`: saved isotonic calibrator.
- `artifacts/model_metadata.json`: saved model metadata and held-out metrics.
- `artifacts/baseline_stats.json`: feature baseline and training medians.
- `artifacts/feature_contract.json`: materialized from the saved model metadata; its SHA-256 contract identity is validated by serving.
- `reports/load_benchmark.json`: measured single-process local benchmark, including host and request conditions.
- `.github/workflows/ci.yml`: committed CI workflow that verifies the contract,
  tests, then builds and starts the Docker image on its next remote run.

## Requires the official Kaggle archive

The following are intentionally not fabricated when the Home Credit archive is unavailable:

- `reports/fairness_report.json`
- `reports/policy_frontier.json`
- `artifacts/feature_store.sqlite`

After accepting the Home Credit competition terms and downloading the official
archive, generate them with:

```bash
python scripts/train_model.py --archive /absolute/path/home-credit-default-risk.zip
python scripts/evaluate_fairness.py --archive /absolute/path/home-credit-default-risk.zip
python scripts/backfill_feature_store.py --archive /absolute/path/home-credit-default-risk.zip
```

`train_model.py` writes the policy frontier and fresh feature contract as part
of a fully reproducible retraining run. The public dataset has no clean
absolute application timestamp, so feature snapshots retain the documented
point-in-time limitation.

## Docker verification

The Dockerfile could not be locally executed because the Docker Desktop daemon
was unavailable. The committed GitHub Actions workflow will build and start the
image on its next push or pull-request run. A local build additionally requires
a running Docker daemon:

```bash
docker build --tag credit-risk-serving:local .
docker run --rm -p 8000:8000 credit-risk-serving:local
```

The project remains a local public-data engineering demonstration; it is not a
deployed cloud lending system.
