"""Append-only local model-registry workflow for governed demonstrations.

The registry stores metadata and artifact digests, never model bytes. It is a
portable local control plane, not a replacement for a managed model registry.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path


class RegistryError(ValueError):
    pass


def _timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _event_hash(event: dict[str, object]) -> str:
    payload = {key: value for key, value in event.items() if key != "event_hash"}
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _events(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            result.append(json.loads(line))
    return result


def _append(path: Path, event: dict[str, object]) -> dict[str, object]:
    existing = _events(path)
    chained = dict(event)
    chained["previous_event_hash"] = existing[-1].get("event_hash", "GENESIS") if existing else "GENESIS"
    chained["event_hash"] = _event_hash(chained)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(chained, sort_keys=True) + "\n")
    return chained


def current_models(path: Path) -> dict[str, dict[str, object]]:
    models: dict[str, dict[str, object]] = {}
    for event in _events(path):
        model_id = str(event["model_id"])
        if event["event_type"] == "registered":
            models[model_id] = dict(event)
            models[model_id]["status"] = "registered"
        elif model_id in models:
            models[model_id]["status"] = event["event_type"]
            models[model_id]["last_transition_at"] = event["timestamp"]
    return models


def register_model(path: Path, model_id: str, artifact_sha256: dict[str, str], metadata: dict[str, object]) -> dict[str, object]:
    if model_id in current_models(path):
        raise RegistryError(f"model_id already registered: {model_id}")
    if not artifact_sha256 or any(len(value) != 64 for value in artifact_sha256.values()):
        raise RegistryError("artifact_sha256 must contain SHA-256 digests")
    return _append(path, {
        "event_type": "registered", "model_id": model_id, "timestamp": _timestamp(),
        "artifact_sha256": artifact_sha256, "metadata": metadata,
    })


_ALLOWED_TRANSITIONS = {
    "human_approved": {"registered"},
    "shadow": {"human_approved"},
    "canary": {"human_approved", "shadow"},
    "champion": {"canary"},
    "rejected": {"registered", "human_approved", "shadow", "canary"},
    "rolled_back": {"champion"},
}


def transition_model(path: Path, model_id: str, target: str, actor: str, justification: str) -> dict[str, object]:
    if target not in _ALLOWED_TRANSITIONS:
        raise RegistryError(f"unsupported target state: {target}")
    if len(justification.strip()) < 10:
        raise RegistryError("justification must contain at least 10 characters")
    model = current_models(path).get(model_id)
    if model is None:
        raise RegistryError(f"unknown model_id: {model_id}")
    current = str(model["status"])
    if current not in _ALLOWED_TRANSITIONS[target]:
        raise RegistryError(f"cannot transition {model_id} from {current} to {target}")
    return _append(path, {
        "event_type": target, "model_id": model_id, "timestamp": _timestamp(),
        "actor": actor, "justification": justification,
    })


def verify_registry(path: Path) -> bool:
    previous = "GENESIS"
    for event in _events(path):
        if event.get("previous_event_hash") != previous or event.get("event_hash") != _event_hash(event):
            return False
        previous = str(event["event_hash"])
    return True
