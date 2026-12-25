"""Workflow stages, their display names and progress weights (weights total 100)."""
from __future__ import annotations

from typing import NamedTuple


class Stage(NamedTuple):
    key: str
    title: str
    agent: str
    weight: int
    milestone: str


STAGES = [
    Stage("planning", "Research planning", "Research Planning Agent", 6, "Research planning completed"),
    Stage("literature", "Literature research", "Academic Literature Research Agent", 10, "Literature retrieval completed"),
    Stage("review", "Literature review", "Literature Review Agent", 10, "Literature review completed"),
    Stage("gaps", "Research gap identification", "Research Gap Identification Agent", 7, "Research gaps identified"),
    Stage("methodology", "Research methodology", "Research Methodology Agent", 8, "Methodology completed"),
    Stage("analysis", "Data analysis", "Data Analysis and Experimental Agent", 10, "Data analysis completed"),
    Stage("outline", "Manuscript outline", "Academic Research Paper Writing Agent", 3, "Manuscript outline completed"),
    Stage("writing", "Manuscript writing", "Academic Research Paper Writing Agent", 16, "Initial manuscript completed"),
    Stage("verification", "Reference verification", "Citation and Reference Verification Agent", 5, "Reference verification completed"),
    Stage("peer_review", "Peer review", "Academic Peer Review Agent", 6, "Peer review completed"),
    Stage("revision", "Manuscript revision", "Manuscript Revision Agent", 7, "Manuscript revision completed"),
    Stage("humanization", "Language refinement", "Academic Humanization Agent", 6, "Humanization completed"),
    Stage("integrity", "Final integrity verification", "Final Integrity Verification", 4, "Final integrity verification completed"),
    Stage("export", "Final documents", "Document Generation Service", 2, "Final documents generated"),
]
ORDER = [s.key for s in STAGES]
BY_KEY = {s.key: s for s in STAGES}


def next_title(key: str) -> str | None:
    index = ORDER.index(key) + 1
    return STAGES[index].title if index < len(STAGES) else None
