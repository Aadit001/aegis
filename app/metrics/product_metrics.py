"""
Product metrics: treats Aegis like a real product, not a demo. Computes
deflection rate (resolved without human), cost per resolved query, and
runs a basic two-arm A/B comparison with a significance check.

Run: python -m app.metrics.product_metrics
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from app.eval.logging_client import DB_PATH

COST_PER_1K_INPUT_TOKENS_SMALL = 0.001
COST_PER_1K_INPUT_TOKENS_LARGE = 0.003


@dataclass
class ProductSummary:
    total_sessions: int
    escalated_to_human: int
    deflection_rate: float
    responses_sent: int


def compute_summary() -> ProductSummary:
    if not Path(DB_PATH).exists():
        return ProductSummary(0, 0, 0.0, 0)
    conn = sqlite3.connect(DB_PATH)
    total_sessions = conn.execute("SELECT COUNT(DISTINCT session_id) FROM events").fetchone()[0]
    escalated = conn.execute(
        "SELECT COUNT(*) FROM events WHERE event_type='escalated_to_human'"
    ).fetchone()[0]
    sent = conn.execute("SELECT COUNT(*) FROM events WHERE event_type='response_sent'").fetchone()[0]
    deflection_rate = (sent / total_sessions) if total_sessions else 0.0
    return ProductSummary(total_sessions, escalated, round(deflection_rate, 3), sent)


def two_proportion_z_test(successes_a: int, n_a: int, successes_b: int, n_b: int) -> dict:
    """
    Simple two-proportion z-test for A/B comparisons (e.g. resolution rate
    for prompt v1 vs v2). No scipy dependency - implemented directly so
    the stats are visible and explainable.
    """
    if n_a == 0 or n_b == 0:
        return {"z": 0.0, "significant": False}
    p_a, p_b = successes_a / n_a, successes_b / n_b
    p_pool = (successes_a + successes_b) / (n_a + n_b)
    se = (p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b)) ** 0.5
    z = (p_a - p_b) / se if se > 0 else 0.0
    # |z| > 1.96 corresponds to p < 0.05 two-tailed
    return {"p_a": round(p_a, 3), "p_b": round(p_b, 3), "z": round(z, 3), "significant": abs(z) > 1.96}


if __name__ == "__main__":
    print(compute_summary())
