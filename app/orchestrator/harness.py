"""
Hand-built agent harness: plan -> act -> observe -> reflect -> retry.

This intentionally avoids a black-box framework so the control flow is
fully visible - this is the piece to walk an interviewer through to show
you understand what's happening underneath LangGraph/CrewAI/etc.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from app.eval.logging_client import log_event
from app.guardrails.checks import check_input, check_output
from app.hitl.review_queue import needs_human_review, enqueue_for_review


class StepStatus(str, Enum):
    OK = "ok"
    RETRY = "retry"
    FAILED = "failed"


@dataclass
class Step:
    name: str
    fn: Callable[[dict], dict]
    max_retries: int = 2
    timeout_s: float = 15.0


@dataclass
class HarnessResult:
    output: str
    trace: list[dict] = field(default_factory=list)
    escalated_to_human: bool = False


class AgentHarness:
    """
    Runs a sequence of steps against a shared state dict, with per-step
    retry and a guardrail + HITL gate before returning to the user.
    """

    def __init__(self, steps: list[Step]):
        self.steps = steps

    def run(self, query: str, session_id: str) -> HarnessResult:
        state = {"query": query, "session_id": session_id}
        trace = []

        # 1. Input guardrail runs before any model call.
        blocked_reason = check_input(query)
        if blocked_reason:
            log_event(session_id, "input_blocked", {"reason": blocked_reason})
            return HarnessResult(
                output="I can't help with that request.",
                trace=[{"step": "guardrail_input", "status": "blocked", "reason": blocked_reason}],
            )

        # 2. Plan -> act -> observe loop over each configured step.
        for step in self.steps:
            attempt = 0
            while attempt <= step.max_retries:
                start = time.time()
                try:
                    state = step.fn(state)
                    trace.append({
                        "step": step.name,
                        "status": StepStatus.OK,
                        "latency_s": round(time.time() - start, 3),
                        "attempt": attempt,
                    })
                    break
                except Exception as exc:  # noqa: BLE001 - harness needs to catch broadly
                    attempt += 1
                    trace.append({
                        "step": step.name,
                        "status": StepStatus.RETRY if attempt <= step.max_retries else StepStatus.FAILED,
                        "error": str(exc),
                        "attempt": attempt,
                    })
                    if attempt > step.max_retries:
                        log_event(session_id, "step_failed", {"step": step.name, "error": str(exc)})
                        return HarnessResult(
                            output=(
                                "I hit an error completing that request. "
                                "It's been logged - please try again or contact support."
                            ),
                            trace=trace,
                        )

        draft_output = state.get("output", "")

        # 3. Output guardrail before anything reaches the user.
        redacted_output, flagged = check_output(draft_output)

        # 4. Human-in-the-loop gate for low-confidence or high-risk answers.
        if flagged or needs_human_review(state):
            enqueue_for_review(session_id, query, redacted_output, state)
            log_event(session_id, "escalated_to_human", {})
            return HarnessResult(
                output=(
                    "This one needs a quick human check before I send it - "
                    "you'll get a response shortly."
                ),
                trace=trace,
                escalated_to_human=True,
            )

        log_event(session_id, "response_sent", {"output_len": len(redacted_output)})
        return HarnessResult(output=redacted_output, trace=trace)
