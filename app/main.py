"""
CLI entrypoint: python -m app.main "How do I request VPN access?"
"""
from __future__ import annotations

import sys
import uuid

from app.agents.retrieval_agent import run as run_retrieval_agent
from app.orchestrator.harness import AgentHarness, Step
from app.orchestrator.model_router import route


def retrieval_step(state: dict) -> dict:
    decision = route(state["query"])
    result = run_retrieval_agent(state["query"], model=decision.model)
    state["output"] = result["output"]
    state["query_class"] = decision.query_class.value
    state["confidence"] = 1.0 if result["chunks_used"] else 0.3
    return state


def main():
    query = " ".join(sys.argv[1:]) or "How do I request VPN access?"
    harness = AgentHarness(steps=[Step(name="retrieval_agent", fn=retrieval_step)])
    result = harness.run(query, session_id=str(uuid.uuid4()))

    print(f"\nQuery: {query}\n")
    print(f"Answer: {result.output}\n")
    if result.escalated_to_human:
        print("[Escalated to human review]")
    print("Trace:")
    for step in result.trace:
        print(f"  - {step}")


if __name__ == "__main__":
    main()
