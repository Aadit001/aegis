"""
Ingestion pipeline: read docs -> chunk -> embed -> store in Chroma with
OKF metadata attached to every chunk (see knowledge_schema.py).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from app.rag.knowledge_schema import DocMetadata

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def get_collection(db_path: str = "./data/chroma"):
    client = chromadb.PersistentClient(path=db_path)
    embed_fn = embedding_functions.DefaultEmbeddingFunction()
    return client.get_or_create_collection("aegis_docs", embedding_function=embed_fn)


def ingest_file(
    doc_id: str,
    title: str,
    text: str,
    db_path: str = "./data/chroma",
    owner: str = "unassigned",
    source_system: str = "upload",
    confidence: float = 1.0,
) -> DocMetadata:
    collection = get_collection(db_path)
    meta = DocMetadata(
        doc_id=doc_id,
        title=title,
        owner=owner,
        source_system=source_system,
        last_verified=dt.date.today(),
        confidence=confidence,
    )
    chunks = chunk_text(text)
    ids = [f"{meta.doc_id}::chunk{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "doc_id": meta.doc_id,
            "title": meta.title,
            "owner": meta.owner,
            "source_system": meta.source_system,
            "last_verified": meta.last_verified.isoformat(),
            "confidence": meta.confidence,
            "deprecated": meta.deprecated,
        }
        for _ in chunks
    ]
    collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
    return meta


def list_ingested_docs(db_path: str = "./data/chroma") -> list[dict]:
    collection = get_collection(db_path)
    data = collection.get(include=["metadatas"])
    seen: dict[str, dict] = {}
    for meta in data["metadatas"]:
        doc_id = meta["doc_id"]
        if doc_id not in seen:
            seen[doc_id] = {**meta, "chunk_count": 0}
        seen[doc_id]["chunk_count"] += 1
    return list(seen.values())


def ingest_directory(doc_dir: str, db_path: str = "./data/chroma") -> int:
    total_chunks = 0
    for path in Path(doc_dir).glob("*.md"):
        text = path.read_text()
        meta = ingest_file(
            doc_id=path.stem,
            title=path.stem.replace("_", " ").title(),
            text=text,
            db_path=db_path,
            source_system="local_markdown",
        )
        n_chunks = len(chunk_text(text))
        total_chunks += n_chunks
        print(f"Ingested {path.name}: {n_chunks} chunks")

    return total_chunks


if __name__ == "__main__":
    import sys

    directory = sys.argv[1] if len(sys.argv) > 1 else "data/docs"
    n = ingest_directory(directory)
    print(f"Done. {n} chunks indexed.")
