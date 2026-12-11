"""Compare offline rebuilt feature values with versioned online snapshots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "credit-risk-customer-lifecycle-analytics"))
sys.path.insert(0, str(ROOT))

from src.credit_lifecycle.home_credit import build_home_credit_features  # noqa: E402
from src.ml_monitoring.feature_store import SQLiteFeatureStore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify offline/online feature parity.")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--database", type=Path, default=ROOT / "artifacts" / "feature_store.sqlite")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args()

    metadata = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))
    baseline = json.loads((ROOT / "artifacts" / "baseline_stats.json").read_text(encoding="utf-8"))
    contract = json.loads((ROOT / "artifacts" / "feature_contract.json").read_text(encoding="utf-8"))
    feature_names = metadata["feature_names"]
    frame, _ = build_home_credit_features(args.archive)
    offline = frame[feature_names].replace([np.inf, -np.inf], np.nan).fillna(baseline["medians"])
    sample_size = min(args.sample_size, len(frame))
    indices = np.linspace(0, len(frame) - 1, sample_size, dtype=int)
    store = SQLiteFeatureStore(args.database)
    mismatches = 0
    max_abs_difference = 0.0
    for index in indices:
        applicant_id = int(frame.iloc[index]["SK_ID_CURR"])
        online = store.get(applicant_id, contract["contract_sha256"])["feature_values"]
        expected = offline.iloc[index].to_numpy(dtype=float)
        actual = np.asarray([online[name] for name in feature_names], dtype=float)
        difference = float(np.max(np.abs(expected - actual)))
        max_abs_difference = max(max_abs_difference, difference)
        if not np.allclose(expected, actual, rtol=0.0, atol=args.tolerance):
            mismatches += 1
    report = {
        "rows_checked": int(sample_size),
        "feature_count": len(feature_names),
        "tolerance": args.tolerance,
        "mismatched_rows": mismatches,
        "max_absolute_difference": max_abs_difference,
        "status": "pass" if mismatches == 0 else "fail",
        "feature_contract_sha256": contract["contract_sha256"],
        "claim_boundary": "Sampled parity between deterministic offline rebuild and local SQLite snapshots; not a live distributed feature-store test.",
    }
    destination = ROOT / "reports" / "feature_store_parity_report.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
