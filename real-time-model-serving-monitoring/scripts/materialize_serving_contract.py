"""Persist the runtime feature contract for an already-trained artifact bundle.

This is useful for legacy artifacts trained before the contract was written by
the training pipeline. It does not retrain or alter model weights.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml_monitoring.model import ARTIFACT_DIR, ModelService


def main() -> None:
    service = ModelService()
    destination = ARTIFACT_DIR / "feature_contract.json"
    destination.write_text(json.dumps(service.feature_contract, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "path": str(destination),
        "contract_version": service.feature_contract["contract_version"],
        "contract_sha256": service.feature_contract["contract_sha256"],
        "feature_count": len(service.feature_names),
        "source": "saved model metadata; no retraining performed",
    }, indent=2))


if __name__ == "__main__":
    main()
