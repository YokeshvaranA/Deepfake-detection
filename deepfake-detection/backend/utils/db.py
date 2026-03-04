"""SQLite helpers for detection log persistence."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path


DB_PATH: Path | None = None


def init_db(db_path: Path) -> None:
    """Initialize SQLite database and logs table."""
    global DB_PATH
    DB_PATH = db_path
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS detection_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            media_type TEXT NOT NULL,
            filename TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            processing_time TEXT NOT NULL,
            details_json TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def _connect() -> sqlite3.Connection:
    if DB_PATH is None:
        raise RuntimeError("Database not initialized")
    return sqlite3.connect(DB_PATH)


def insert_log(
    media_type: str,
    filename: str,
    prediction: str,
    confidence: float,
    processing_time: str,
    details: dict,
) -> None:
    """Insert one detection event into SQLite."""
    conn = _connect()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO detection_logs
        (media_type, filename, prediction, confidence, processing_time, details_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            media_type,
            filename,
            prediction,
            confidence,
            processing_time,
            json.dumps(details),
            datetime.utcnow().isoformat(timespec="seconds") + "Z",
        ),
    )
    conn.commit()
    conn.close()


def fetch_history(limit: int = 100) -> list[dict]:
    """Fetch latest detection events in reverse chronological order."""
    conn = _connect()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, media_type, filename, prediction, confidence, processing_time, details_json, created_at
        FROM detection_logs
        ORDER BY id DESC
        LIMIT ?
        """,
        (max(1, min(limit, 500)),),
    )
    rows = cur.fetchall()
    conn.close()

    history = []
    for row in rows:
        item = dict(row)
        item["details"] = json.loads(item.pop("details_json") or "{}")
        history.append(item)
    return history
