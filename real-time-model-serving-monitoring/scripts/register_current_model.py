"""Register the locally built artifact bundle without moving or loading it remotely."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml_monitoring.lineage import model_lineage
from src.ml_monitoring.model import ARTIFACT_DIR, ModelService
from src.ml_monitoring.registry import register_model


def git_commit() -> str:
    try:
        # This repository is part of a monorepo. Scope lineage to the most recent
        # commit that touched this project, rather than an unrelated sibling.
        return subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", "."], cwd=PROJECT_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--registry", type=Path, default=ARTIFACT_DIR / "model_registry.jsonl")
    args = parser.parse_args()
    service = ModelService()
    lineage = model_lineage(service.model_path, service.calibrator_path, service.metadata_path, service.model_version, len(service.feature_names))
    event = register_model(
        args.registry,
        args.model_id,
        dict(lineage["artifact_sha256"]),
        {"model_version": service.model_version, "feature_contract_sha256": service.feature_contract["contract_sha256"], "code_commit": git_commit()},
    )
    print(event)


if __name__ == "__main__":
    main()
