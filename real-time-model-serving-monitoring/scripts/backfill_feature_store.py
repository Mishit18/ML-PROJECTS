"""Backfill versioned applicant features into a local SQLite feature store."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pandas.api.types import is_numeric_dtype


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MONOREPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(MONOREPO_ROOT / "credit-risk-customer-lifecycle-analytics"))
sys.path.insert(0, str(PROJECT_ROOT))

from src.credit_lifecycle.home_credit import build_home_credit_features  # noqa: E402
from src.ml_monitoring.feature_contract import build_feature_contract  # noqa: E402
from src.ml_monitoring.feature_store import SQLiteFeatureStore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill Home Credit features into SQLite.")
    parser.add_argument("--archive", type=Path, required=True, help="Official Kaggle Home Credit ZIP")
    parser.add_argument("--database", type=Path, default=PROJECT_ROOT / "artifacts" / "feature_store.sqlite")
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()

    frame, _ = build_home_credit_features(args.archive)
    excluded = {"SK_ID_CURR", "TARGET", "CODE_GENDER"}
    feature_names = [name for name in frame.columns if name not in excluded and is_numeric_dtype(frame[name])]
    contract = build_feature_contract(feature_names)
    medians = json.loads((PROJECT_ROOT / "artifacts" / "baseline_stats.json").read_text(encoding="utf-8"))["medians"]
    numeric = frame[feature_names].replace([np.inf, -np.inf], np.nan).fillna(medians)
    store = SQLiteFeatureStore(args.database)
    status = "not_verifiable_from_public_data_no_absolute_application_timestamp"

    batch: list[tuple[int, dict[str, float]]] = []
    for applicant_id, values in zip(frame["SK_ID_CURR"], numeric.to_dict(orient="records"), strict=True):
        batch.append((int(applicant_id), {name: float(value) for name, value in values.items()}))
        if len(batch) >= args.batch_size:
            store.upsert_many(batch, contract["contract_sha256"], contract["contract_version"], status)
            batch.clear()
    if batch:
        store.upsert_many(batch, contract["contract_sha256"], contract["contract_version"], status)

    print(json.dumps({"database": str(args.database), "rows": len(frame), "contract_sha256": contract["contract_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
