"""
Agentic RAG: unlike naive "retrieve-then-answer", this agent decides
*whether* to retrieve, decomposes multi-part questions into sub-queries,
and can loop for a second retrieval pass if the first result is thin.
"""
from __future__ import annotations

from app.orchestrator.llm_client import chat
from app.prompts.registry import registry
from app.rag.retriever import HybridRetriever, RetrievedChunk

MIN_CONTEXT_CHARS = 200
MAX_HOPS = 2
DEFAULT_MODEL = "openrouter/free"


def _format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{c.doc_id}] {c.text}" for c in chunks)


def _decompose(query: str) -> list[str]:
    """Ask the model whether the query needs splitting into sub-questions."""
    text = chat(
        model=DEFAULT_MODEL,
        system=(
            "If the user question requires looking up more than one distinct "
            "fact, split it into separate sub-questions, one per line. "
            "Otherwise return the question unchanged."
        ),
        user=query,
        max_tokens=200,
    ).strip()
    return [line.strip("- ").strip() for line in text.splitlines() if line.strip()]


def run(query: str, model: str = DEFAULT_MODEL) -> dict:
    retriever = HybridRetriever()
    sub_queries = _decompose(query)

    all_chunks: list[RetrievedChunk] = []
    for sq in sub_queries:
        chunks = retriever.retrieve(sq, k=4)
        if sum(len(c.text) for c in chunks) < MIN_CONTEXT_CHARS:
            chunks += retriever.retrieve(sq, k=8)
        all_chunks.extend(chunks)

    context = _format_context(all_chunks[:10])
    prompt = registry.get("retrieval_agent")
    system = prompt.system.format(context=context or "No relevant documents found.")

    answer = chat(model=model, system=system, user=query, max_tokens=600)

    return {
        "output": answer,
        "sub_queries": sub_queries,
        "chunks_used": [c.doc_id for c in all_chunks[:10]],
        "prompt_version": prompt.version,
    }
