"""LangGraph state. Research content lives in the database; the state holds only control data."""
from __future__ import annotations

from typing import Any, TypedDict


class ResearchState(TypedDict, total=False):
    project_id: str
    run_id: str
    start_at: str
    signals: dict[str, Any]      # what the last agents reported, used for routing
    counters: dict[str, int]     # how often each node ran, for loop limits and duplicate detection
    limits: dict[str, int]       # loop counts since the last human decision
    feedback: dict[str, str]     # researcher feedback waiting for a stage
    decision: dict[str, str]     # last decision for each gate
    late: bool                   # True once the manuscript has passed peer review
