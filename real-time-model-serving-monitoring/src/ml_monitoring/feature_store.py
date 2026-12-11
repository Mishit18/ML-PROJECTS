"""SQLite feature snapshots for reproducible local online-feature lookup."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


class FeatureStoreUnavailable(RuntimeError):
    pass


class SQLiteFeatureStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    @property
    def available(self) -> bool:
        return self.database_path.exists()

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS applicant_feature_snapshot (
                    applicant_id INTEGER NOT NULL,
                    feature_contract_sha256 TEXT NOT NULL,
                    feature_values_json TEXT NOT NULL,
                    feature_version TEXT NOT NULL,
                    generated_at TEXT NOT NULL,
                    point_in_time_status TEXT NOT NULL,
                    PRIMARY KEY (applicant_id, feature_contract_sha256)
                )
                """
            )

    def upsert_many(
        self,
        rows: list[tuple[int, dict[str, float]]],
        contract_sha256: str,
        feature_version: str,
        point_in_time_status: str,
    ) -> None:
        self.initialize()
        generated_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        payload = [
            (applicant_id, contract_sha256, json.dumps(values, sort_keys=True, separators=(",", ":")), feature_version, generated_at, point_in_time_status)
            for applicant_id, values in rows
        ]
        with sqlite3.connect(self.database_path) as connection:
            connection.executemany(
                """
                INSERT OR REPLACE INTO applicant_feature_snapshot
                (applicant_id, feature_contract_sha256, feature_values_json, feature_version, generated_at, point_in_time_status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                payload,
            )

    def get(self, applicant_id: int, contract_sha256: str) -> dict[str, object]:
        if not self.available:
            raise FeatureStoreUnavailable(f"feature store unavailable at {self.database_path}; run backfill_feature_store.py")
        with sqlite3.connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT feature_values_json, feature_version, generated_at, point_in_time_status
                FROM applicant_feature_snapshot
                WHERE applicant_id = ? AND feature_contract_sha256 = ?
                """,
                (applicant_id, contract_sha256),
            ).fetchone()
        if row is None:
            raise KeyError(f"no compatible feature snapshot for applicant_id={applicant_id}")
        return {"feature_values": json.loads(row[0]), "feature_version": row[1], "generated_at": row[2], "point_in_time_status": row[3]}
