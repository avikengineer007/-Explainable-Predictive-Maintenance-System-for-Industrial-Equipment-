"""SQLite persistence for prediction logs and maintenance history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.config import DB_PATH


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize SQLite tables for prediction logs and maintenance history."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                pipeline TEXT NOT NULL,
                equipment_id TEXT NOT NULL,
                model_version TEXT NOT NULL,
                prediction_value REAL NOT NULL,
                health_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                is_anomaly INTEGER NOT NULL,
                drift_warning INTEGER NOT NULL,
                explanation TEXT NOT NULL,
                recommendations TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS maintenance_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                equipment_id TEXT NOT NULL,
                action TEXT NOT NULL,
                notes TEXT
            )
            """
        )
        conn.commit()


def log_prediction(
    pipeline: str,
    equipment_id: str,
    model_version: str,
    prediction_value: float,
    health_score: float,
    risk_level: str,
    is_anomaly: bool,
    drift_warning: bool,
    explanation: str,
    recommendations: List[str],
    db_path: Path = DB_PATH,
) -> None:
    """Insert a prediction record into SQLite."""
    init_db(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (
                timestamp, pipeline, equipment_id, model_version,
                prediction_value, health_score, risk_level,
                is_anomaly, drift_warning, explanation, recommendations
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                pipeline,
                equipment_id,
                model_version,
                float(prediction_value),
                float(health_score),
                risk_level,
                int(is_anomaly),
                int(drift_warning),
                explanation,
                json.dumps(recommendations),
            ),
        )
        conn.commit()


def get_recent_predictions(limit: int = 50, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Fetch recent prediction logs."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM prediction_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def add_maintenance_record(
    equipment_id: str, action: str, notes: str = "", db_path: Path = DB_PATH
) -> None:
    """Log a maintenance action."""
    init_db(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO maintenance_history (timestamp, equipment_id, action, notes) VALUES (?, ?, ?, ?)",
            (ts, equipment_id, action, notes),
        )
        conn.commit()


def get_maintenance_history(limit: int = 50, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Fetch maintenance history records."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM maintenance_history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
