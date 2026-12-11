"""Immutable-identifying metadata for the locally loaded model bundle."""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_lineage(
    model_path: Path,
    calibrator_path: Path,
    metadata_path: Path,
    model_version: str,
    feature_count: int,
) -> dict[str, object]:
    artifacts = {"model": model_path, "metadata": metadata_path}
    if calibrator_path.exists():
        artifacts["calibrator"] = calibrator_path
    return {
        "model_version": model_version,
        "feature_count": feature_count,
        "artifact_sha256": {name: file_sha256(path) for name, path in artifacts.items()},
        "lineage_scope": "local artifact identity; training-data snapshot and source commit are future extensions",
    }
