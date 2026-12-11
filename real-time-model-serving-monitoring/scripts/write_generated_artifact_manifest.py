"""Record reproducible evidence for locally generated data-derived artifacts."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_evidence(path: Path) -> dict[str, object]:
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)}


def main() -> None:
    artifacts = ROOT / "artifacts"
    reports = ROOT / "reports"
    feature_store = artifacts / "feature_store.sqlite"
    with sqlite3.connect(feature_store) as connection:
        feature_rows = connection.execute("SELECT COUNT(*) FROM applicant_feature_snapshot").fetchone()[0]
        contracts = connection.execute("SELECT COUNT(DISTINCT feature_contract_sha256) FROM applicant_feature_snapshot").fetchone()[0]
    contract = json.loads((artifacts / "feature_contract.json").read_text(encoding="utf-8"))
    metadata = json.loads((artifacts / "model_metadata.json").read_text(encoding="utf-8"))
    manifest = {
        "claim_boundary": "Generated locally from the official authenticated Kaggle Home Credit download; source archive and SQLite feature store are intentionally not committed.",
        "feature_contract_sha256": contract["contract_sha256"],
        "training_data_snapshot": metadata.get("training_data_snapshot"),
        "feature_store": {**file_evidence(feature_store), "applicant_rows": int(feature_rows), "distinct_contracts": int(contracts)},
        "fairness_report": file_evidence(reports / "fairness_report.json"),
        "policy_frontier": file_evidence(reports / "policy_frontier.json"),
        "feature_store_parity_report": file_evidence(reports / "feature_store_parity_report.json"),
    }
    destination = reports / "generated_artifact_manifest.json"
    destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
