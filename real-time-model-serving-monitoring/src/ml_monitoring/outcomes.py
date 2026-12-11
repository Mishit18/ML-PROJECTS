"""Durable delayed-label monitoring for local credit-risk demonstrations."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


def utc_timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class OutcomeStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self._initialize()

    def _initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS decision_event (
                    request_id TEXT PRIMARY KEY,
                    decision_timestamp TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    probability_default REAL NOT NULL,
                    decision TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS outcome_event (
                    request_id TEXT PRIMARY KEY,
                    defaulted INTEGER NOT NULL CHECK(defaulted IN (0, 1)),
                    observed_at TEXT NOT NULL,
                    FOREIGN KEY(request_id) REFERENCES decision_event(request_id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS override_event (
                    override_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    override_decision TEXT NOT NULL,
                    justification TEXT NOT NULL,
                    overridden_at TEXT NOT NULL,
                    FOREIGN KEY(request_id) REFERENCES decision_event(request_id)
                )
                """
            )

    def record_decision(self, record: dict[str, object]) -> None:
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO decision_event
                (request_id, decision_timestamp, model_version, policy_version, probability_default, decision)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record["request_id"], record["decision_timestamp"], record["model_version"],
                    record["policy_version"], record["probability_default"], record["decision"],
                ),
            )

    def record_outcome(self, request_id: str, defaulted: bool, observed_at: str | None = None) -> None:
        with sqlite3.connect(self.database_path) as connection:
            exists = connection.execute("SELECT 1 FROM decision_event WHERE request_id = ?", (request_id,)).fetchone()
            if exists is None:
                raise KeyError(f"unknown request_id={request_id}")
            connection.execute(
                "INSERT OR REPLACE INTO outcome_event (request_id, defaulted, observed_at) VALUES (?, ?, ?)",
                (request_id, int(defaulted), observed_at or utc_timestamp()),
            )

    def get_outcome(self, request_id: str) -> dict[str, object] | None:
        """Return the matured label for review without exposing any feature data."""
        with sqlite3.connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT defaulted, observed_at FROM outcome_event WHERE request_id = ?", (request_id,)
            ).fetchone()
        if row is None:
            return None
        return {"defaulted": bool(row[0]), "observed_at": str(row[1])}

    def record_override(self, request_id: str, reviewer_id: str, override_decision: str, justification: str) -> dict[str, object]:
        with sqlite3.connect(self.database_path) as connection:
            if connection.execute("SELECT 1 FROM decision_event WHERE request_id = ?", (request_id,)).fetchone() is None:
                raise KeyError(f"unknown request_id={request_id}")
            timestamp = utc_timestamp()
            cursor = connection.execute(
                "INSERT INTO override_event (request_id, reviewer_id, override_decision, justification, overridden_at) VALUES (?, ?, ?, ?, ?)",
                (request_id, reviewer_id, override_decision, justification, timestamp),
            )
        return {"override_id": int(cursor.lastrowid), "request_id": request_id, "reviewer_id": reviewer_id, "override_decision": override_decision, "justification": justification, "overridden_at": timestamp}

    def get_overrides(self, request_id: str) -> list[dict[str, object]]:
        with sqlite3.connect(self.database_path) as connection:
            rows = connection.execute("SELECT override_id, reviewer_id, override_decision, justification, overridden_at FROM override_event WHERE request_id = ? ORDER BY override_id", (request_id,)).fetchall()
        return [{"override_id": int(row[0]), "reviewer_id": row[1], "override_decision": row[2], "justification": row[3], "overridden_at": row[4]} for row in rows]

    def performance_report(self, model_version: str | None = None) -> dict[str, object]:
        query = """
            SELECT d.probability_default, o.defaulted
            FROM decision_event d JOIN outcome_event o ON d.request_id = o.request_id
        """
        params: tuple[object, ...] = ()
        if model_version:
            query += " WHERE d.model_version = ?"
            params = (model_version,)
        with sqlite3.connect(self.database_path) as connection:
            rows = connection.execute(query, params).fetchall()
        if not rows:
            return {"matured_outcomes": 0, "observed_default_rate": None, "mean_predicted_default_probability": None, "brier_score": None, "calibration_gap": None}
        probabilities = np.asarray([row[0] for row in rows], dtype=float)
        outcomes = np.asarray([row[1] for row in rows], dtype=float)
        observed = float(outcomes.mean())
        predicted = float(probabilities.mean())
        return {
            "matured_outcomes": int(outcomes.size),
            "observed_default_rate": round(observed, 6),
            "mean_predicted_default_probability": round(predicted, 6),
            "brier_score": round(float(np.mean((probabilities - outcomes) ** 2)), 6),
            "calibration_gap": round(abs(predicted - observed), 6),
        }
