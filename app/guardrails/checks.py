"""
Guardrails layer: input checks run before any model call, output checks
run before anything reaches the user. Every trigger is logged so it also
feeds the eval/monitoring layer.
"""
from __future__ import annotations

import re

# Very small demo patterns - in production swap for a classifier
# (e.g. a moderation model call) plus a maintained regex/PII library.
_PROMPT_INJECTION_PATTERNS = [
    r"ignore (all|previous) instructions",
    r"you are now",
    r"disregard (your|the) (system|previous) prompt",
]

_PII_PATTERNS = {
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d[ -]*?){13,16}\b",
    "email": r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
}

_OUT_OF_SCOPE_TOPICS = ["salary negotiation advice", "legal advice", "medical advice"]


def check_input(query: str) -> str | None:
    """Returns a block reason if the input should be rejected, else None."""
    lowered = query.lower()
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return "prompt_injection_suspected"
    for topic in _OUT_OF_SCOPE_TOPICS:
        if topic in lowered:
            return f"out_of_scope:{topic}"
    return None


def check_output(text: str) -> tuple[str, bool]:
    """
    Redacts PII from the model's draft answer and flags the response for
    human review if anything sensitive was found. Returns (redacted_text, flagged).
    """
    flagged = False
    redacted = text
    for label, pattern in _PII_PATTERNS.items():
        if re.search(pattern, redacted):
            flagged = True
            redacted = re.sub(pattern, f"[redacted-{label}]", redacted)
    return redacted, flagged
