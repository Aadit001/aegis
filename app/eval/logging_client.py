"""
Structured event logging. Every harness step, guardrail trigger, and
response writes here - this is the raw feed for both the eval dashboard
and the product metrics layer (deflection rate, cost per query, etc).
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

DB_PATH = Path("./data/aegis_logs.db")


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT, event_type TEXT, payload_json TEXT, created_at TEXT
        )"""
    )
    return conn


def log_event(session_id: str, event_type: str, payload: dict):
    conn = _conn()
    conn.execute(
        "INSERT INTO events (session_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?)",
        (session_id, event_type, json.dumps(payload, default=str), dt.datetime.utcnow().isoformat()),
    )
    conn.commit()
