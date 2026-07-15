"""
Hybrid retrieval: semantic search (Chroma) + keyword search (BM25),
merged and re-ranked. Pure vector search misses exact-match queries like
error codes or ticket IDs - BM25 catches those.
"""
from __future__ import annotations

from dataclasses import dataclass

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi


@dataclass
class RetrievedChunk:
    doc_id: str
    title: str
    text: str
    score: float
    source: str  # "semantic" | "keyword" | "hybrid"


class HybridRetriever:
    def __init__(self, db_path: str = "./data/chroma", collection_name: str = "aegis_docs"):
        client = chromadb.PersistentClient(path=db_path)
        embed_fn = embedding_functions.DefaultEmbeddingFunction()
        self.collection = client.get_or_create_collection(collection_name, embedding_function=embed_fn)
        self._bm25 = None
        self._bm25_docs: list[tuple[str, dict, str]] = []
        self._build_bm25_index()

    def _build_bm25_index(self):
        data = self.collection.get(include=["documents", "metadatas"])
        docs, metas, ids = data["documents"], data["metadatas"], data["ids"]
        if not docs:
            return
        tokenized = [d.lower().split() for d in docs]
        self._bm25 = BM25Okapi(tokenized)
        self._bm25_docs = list(zip(ids, metas, docs))

    def _semantic_search(self, query: str, k: int) -> list[RetrievedChunk]:
        results = self.collection.query(query_texts=[query], n_results=k)
        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            if meta.get("deprecated"):
                continue
            chunks.append(
                RetrievedChunk(
                    doc_id=meta["doc_id"], title=meta["title"], text=doc,
                    score=1 - dist, source="semantic",
                )
            )
        return chunks

    def _keyword_search(self, query: str, k: int) -> list[RetrievedChunk]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(query.lower().split())
        ranked = sorted(zip(scores, self._bm25_docs), key=lambda x: x[0], reverse=True)[:k]
        return [
            RetrievedChunk(doc_id=meta["doc_id"], title=meta["title"], text=doc, score=score, source="keyword")
            for score, (_id, meta, doc) in ranked
            if score > 0 and not meta.get("deprecated")
        ]

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        """Merge semantic + keyword results, dedupe by doc text, keep top-k by score."""
        semantic = self._semantic_search(query, k)
        keyword = self._keyword_search(query, k)
        merged: dict[str, RetrievedChunk] = {}
        for c in semantic + keyword:
            existing = merged.get(c.text)
            if not existing or c.score > existing.score:
                merged[c.text] = c
        ranked = sorted(merged.values(), key=lambda c: c.score, reverse=True)
        return ranked[:k]
