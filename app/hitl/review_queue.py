"""
Human-in-the-loop review queue. Low-confidence or high-risk answers get
routed here instead of going straight to the user. Reviewer decisions are
written back into the eval dataset, closing the feedback loop.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

DB_PATH = Path("./data/hitl_queue.db")

CONFIDENCE_THRESHOLD = 0.6  # below this, escalate to a human


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS review_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT, query TEXT, draft_output TEXT,
            state_json TEXT, status TEXT DEFAULT 'pending',
            reviewer TEXT, final_output TEXT, created_at TEXT
        )"""
    )
    return conn


def needs_human_review(state: dict) -> bool:
    """
    Escalate when: the agent reports low retrieval confidence, or the
    query was classified as a state-changing 'action' (ticket filing,
    account changes) - actions always get a human glance before firing.
    """
    if state.get("confidence", 1.0) < CONFIDENCE_THRESHOLD:
        return True
    if state.get("query_class") == "action":
        return True
    return False


def enqueue_for_review(session_id: str, query: str, draft_output: str, state: dict) -> int:
    conn = _conn()
    cur = conn.execute(
        "INSERT INTO review_queue (session_id, query, draft_output, state_json, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (session_id, query, draft_output, json.dumps(state, default=str), dt.datetime.utcnow().isoformat()),
    )
    conn.commit()
    return cur.lastrowid


def resolve_review(item_id: int, reviewer: str, final_output: str, approved: bool):
    """
    Reviewer decision closes the loop: approved/edited answers get written
    back as labeled examples for the eval regression set.
    """
    conn = _conn()
    conn.execute(
        "UPDATE review_queue SET status=?, reviewer=?, final_output=? WHERE id=?",
        ("approved" if approved else "rejected", reviewer, final_output, item_id),
    )
    conn.commit()

    if approved:
        from app.eval.regression_runner import append_labeled_example
        row = conn.execute("SELECT query FROM review_queue WHERE id=?", (item_id,)).fetchone()
        append_labeled_example(query=row[0], expected_answer=final_output, source="hitl_feedback")
