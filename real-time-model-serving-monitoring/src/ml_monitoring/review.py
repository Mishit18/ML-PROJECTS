"""Read-only, PII-safe decision-review helpers for the local audit trail."""

from __future__ import annotations

import json
from pathlib import Path


def find_audit_record(log_path: Path, request_id: str) -> dict[str, object] | None:
    """Find the newest audit record for an ID; tolerate a partially-written final line."""
    if not log_path.exists():
        return None
    with log_path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
    for line in reversed(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("request_id") == request_id:
            return record
    return None


def recent_audit_records(log_path: Path, limit: int = 20) -> list[dict[str, object]]:
    """Return recent metadata-only records. This remains a local demonstration store."""
    if not log_path.exists():
        return []
    records: list[dict[str, object]] = []
    with log_path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
    for line in reversed(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(records) >= limit:
            break
    return records
