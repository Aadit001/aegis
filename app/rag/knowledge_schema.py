"""
Organizational Knowledge Framework (OKF) layer.

This is what separates "I stuffed some PDFs into a vector DB" from a real
knowledge management design: every chunk carries metadata about its
provenance, freshness, and confidence, and stale/low-confidence docs are
excluded from retrieval rather than silently surfaced.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field


@dataclass
class DocMetadata:
    doc_id: str
    title: str
    owner: str
    source_system: str            # e.g. "confluence", "notion", "gdrive"
    last_verified: dt.date
    confidence: float = 1.0       # 0-1, lowered for auto-ingested/unverified docs
    deprecated: bool = False
    tags: list[str] = field(default_factory=list)

    STALENESS_DAYS = 180

    @property
    def is_stale(self) -> bool:
        return (dt.date.today() - self.last_verified).days > self.STALENESS_DAYS

    @property
    def is_retrievable(self) -> bool:
        """
        A doc is excluded from retrieval if it's deprecated, stale, or
        below a minimum confidence threshold - this is the mechanism that
        keeps the copilot from citing outdated policy.
        """
        return not self.deprecated and not self.is_stale and self.confidence >= 0.5


def filter_retrievable(docs: list[DocMetadata]) -> list[DocMetadata]:
    return [d for d in docs if d.is_retrievable]
