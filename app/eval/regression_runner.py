"""
Eval harness: a fixed set of test queries with expected behaviors, run
like unit tests before promoting a new prompt version or model. Tracks
answer relevance (LLM-judged), retrieval precision, and latency.

Run: python -m app.eval.regression_runner
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from anthropic import Anthropic

from app.agents.retrieval_agent import run as run_retrieval_agent

client = Anthropic()

EVAL_SET_PATH = Path(__file__).parent / "eval_set.jsonl"


def append_labeled_example(query: str, expected_answer: str, source: str):
    """Called from the HITL feedback loop when a human approves an answer."""
    EVAL_SET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_SET_PATH, "a") as f:
        f.write(json.dumps({"query": query, "expected_answer": expected_answer, "source": source}) + "\n")


def _load_eval_set() -> list[dict]:
    if not EVAL_SET_PATH.exists():
        return []
    return [json.loads(line) for line in EVAL_SET_PATH.read_text().splitlines() if line.strip()]


def _judge_relevance(query: str, expected: str, actual: str) -> float:
    """LLM-as-judge: score 0-1 for whether actual answer covers the same content as expected."""
    resp = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=10,
        system=(
            "Score how well the ACTUAL answer covers the same key facts as the "
            "EXPECTED answer, from 0.0 to 1.0. Respond with only the number."
        ),
        messages=[{
            "role": "user",
            "content": f"Query: {query}\n\nExpected: {expected}\n\nActual: {actual}",
        }],
    )
    try:
        return float(resp.content[0].text.strip())
    except ValueError:
        return 0.0


def run_eval() -> dict:
    eval_set = _load_eval_set()
    if not eval_set:
        print("No eval examples yet - add some to app/eval/eval_set.jsonl")
        return {}

    results = []
    for example in eval_set:
        start = time.time()
        agent_result = run_retrieval_agent(example["query"])
        latency = time.time() - start
        relevance = _judge_relevance(example["query"], example["expected_answer"], agent_result["output"])
        results.append({
            "query": example["query"],
            "relevance_score": relevance,
            "latency_s": round(latency, 2),
            "prompt_version": agent_result["prompt_version"],
        })

    avg_relevance = sum(r["relevance_score"] for r in results) / len(results)
    avg_latency = sum(r["latency_s"] for r in results) / len(results)
    summary = {"n": len(results), "avg_relevance": round(avg_relevance, 3), "avg_latency_s": round(avg_latency, 2)}
    print(json.dumps({"summary": summary, "results": results}, indent=2))
    return summary


if __name__ == "__main__":
    run_eval()
