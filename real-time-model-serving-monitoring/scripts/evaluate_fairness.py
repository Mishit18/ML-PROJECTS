"""Generate an offline segment report from public Home Credit holdout-style data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "credit-risk-customer-lifecycle-analytics"))
sys.path.insert(0, str(ROOT))

from src.credit_lifecycle.home_credit import build_home_credit_features  # noqa: E402
from src.ml_monitoring.fairness import segment_performance_report  # noqa: E402


def income_band(income: np.ndarray) -> np.ndarray:
    return np.where(income < 112_500, "low", np.where(income < 202_500, "middle", "high"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate documented segment metrics on Home Credit data.")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--decision-threshold", type=float, default=0.25)
    args = parser.parse_args()

    metadata = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))
    baseline = json.loads((ROOT / "artifacts" / "baseline_stats.json").read_text(encoding="utf-8"))
    frame, _ = build_home_credit_features(args.archive)
    feature_names = metadata["feature_names"]
    features = frame[feature_names].replace([np.inf, -np.inf], np.nan).fillna(baseline["medians"])
    model = joblib.load(ROOT / "artifacts" / "model.joblib")
    calibrator = joblib.load(ROOT / "artifacts" / "calibrator.joblib")
    probability = calibrator.predict(model.predict_proba(features)[:, 1])

    report = {
        "decision_threshold": args.decision_threshold,
        "gender": segment_performance_report(frame["TARGET"], probability, frame["CODE_GENDER"], args.decision_threshold),
        "income_band": segment_performance_report(frame["TARGET"], probability, income_band(frame["AMT_INCOME_TOTAL"].to_numpy()), args.decision_threshold),
        "claim_boundary": "Offline public-data model-risk assessment, not a legal fairness or regulatory-compliance determination.",
    }
    destination = ROOT / "reports" / "fairness_report.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
