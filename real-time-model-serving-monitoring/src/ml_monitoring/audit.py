"""PII-safe append-only audit records for prototype decisions."""

from __future__ import annotations

import json
from hashlib import sha256
from datetime import UTC, datetime
from pathlib import Path


def utc_timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def append_audit_record(log_path: Path, record: dict[str, object]) -> None:
    """Persist metadata only in a tamper-evident local hash chain.

    This detects edits to records after they are written. It is not a substitute
    for a managed immutable audit system or a multi-writer transaction log.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    previous_hash = _last_record_hash(log_path)
    chained_record = dict(record)
    chained_record["previous_record_hash"] = previous_hash
    chained_record["record_hash"] = _record_hash(chained_record)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(chained_record, sort_keys=True) + "\n")


def _canonical_payload(record: dict[str, object]) -> bytes:
    payload = {key: value for key, value in record.items() if key != "record_hash"}
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _record_hash(record: dict[str, object]) -> str:
    return sha256(_canonical_payload(record)).hexdigest()


def _last_record_hash(log_path: Path) -> str:
    if not log_path.exists():
        return "GENESIS"
    with log_path.open("r", encoding="utf-8") as handle:
        for line in reversed(handle.readlines()):
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(candidate.get("record_hash"), str):
                return candidate["record_hash"]
    return "GENESIS"


def verify_audit_chain(log_path: Path) -> dict[str, object]:
    """Verify chain linkage and record content hashes without exposing records."""
    if not log_path.exists():
        return {"status": "valid", "records_checked": 0, "hash_chained_records": 0, "invalid_line": None}

    previous_hash = "GENESIS"
    checked = 0
    chained = 0
    with log_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                return {"status": "invalid", "records_checked": checked, "hash_chained_records": chained, "invalid_line": line_number}
            checked += 1
            if "record_hash" not in record or "previous_record_hash" not in record:
                return {"status": "legacy_unverified", "records_checked": checked, "hash_chained_records": chained, "invalid_line": None}
            if record["previous_record_hash"] != previous_hash or record["record_hash"] != _record_hash(record):
                return {"status": "invalid", "records_checked": checked, "hash_chained_records": chained, "invalid_line": line_number}
            previous_hash = str(record["record_hash"])
            chained += 1
    return {"status": "valid", "records_checked": checked, "hash_chained_records": chained, "invalid_line": None}
