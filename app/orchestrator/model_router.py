"""
Model router: cheap/fast model triages the query, strong model does the
heavy reasoning.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum

from app.orchestrator.llm_client import chat
from app.prompts.registry import registry

SMALL_MODEL = os.getenv("ROUTER_SMALL_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
LARGE_MODEL = os.getenv("ROUTER_LARGE_MODEL", "deepseek/deepseek-chat:free")


class QueryClass(str, Enum):
    SIMPLE = "simple_lookup"
    MULTI_STEP = "multi_step"
    ACTION = "action"


@dataclass
class RoutingDecision:
    query_class: QueryClass
    model: str
    rationale: str


def classify_query(query: str) -> QueryClass:
    prompt = registry.get("triage_router")
    label = chat(model=SMALL_MODEL, system=prompt.system, user=query, max_tokens=20, temperature=0.0).strip()
    try:
        return QueryClass(label)
    except ValueError:
        return QueryClass.MULTI_STEP


def route(query: str) -> RoutingDecision:
    qclass = classify_query(query)
    if qclass == QueryClass.SIMPLE:
        return RoutingDecision(
            query_class=qclass,
            model=SMALL_MODEL,
            rationale="Single-fact lookup - small model answers from top chunk directly.",
        )
    return RoutingDecision(
        query_class=qclass,
        model=LARGE_MODEL,
        rationale="Multi-hop reasoning or state-changing action - full agent loop required.",
    )
