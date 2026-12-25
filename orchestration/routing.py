"""Routing rules. Pure functions of the state, so each can be tested alone."""
from __future__ import annotations

from config import get_settings
from orchestration.state import ResearchState

MAX_GAP_ROUNDS = 1
MAX_METHOD_ROUNDS = 2
MAX_CORRECTIONS = 2
MAX_INTEGRITY_ROUNDS = 2
# Stage to run again when the researcher does not accept a proposal, and the node that follows acceptance.
GATES = {
    "problem": ("planning", "gate_objectives"),
    "objectives": ("planning", "literature"),
    "gaps": ("gaps", "methodology"),
    "methodology": ("methodology", "analysis"),
    "findings": ("analysis", "outline"),
    "structure": ("outline", "writing"),
    "final": ("revision", "export"),
}


def _signal(state: ResearchState, key: str, default=None):
    return (state.get("signals") or {}).get(key, default)


def _limit(state: ResearchState, key: str) -> int:
    return (state.get("limits") or {}).get(key, 0)


def accepted(state: ResearchState, gate: str) -> bool:
    return (state.get("decision") or {}).get(gate) in {"approved", "continued", "skipped"}


def after_literature(state: ResearchState) -> str:
    """Too little literature: search again with broader queries."""
    settings = get_settings()
    enough = _signal(state, "relevant", 0) >= settings.min_relevant_papers
    return "review" if enough or _limit(state, "literature") >= settings.max_literature_rounds else "literature"


def after_gaps(state: ResearchState) -> str:
    """No gap has literature support: review the literature again."""
    if _signal(state, "supported", 0) == 0 and _signal(state, "relevant", 0) > 0 and _limit(state, "gaps") <= MAX_GAP_ROUNDS:
        return "review"
    return "gate_gaps"


def after_methodology(state: ResearchState) -> str:
    return "methodology" if _signal(state, "missing") and _limit(state, "methodology") < MAX_METHOD_ROUNDS else "gate_methodology"


def after_verification(state: ResearchState) -> str:
    if _signal(state, "citation_errors", 0) and _limit(state, "correction") < MAX_CORRECTIONS:
        return "correction"
    return "humanization" if state.get("late") else "peer_review"


def after_review(state: ResearchState) -> str:
    if _signal(state, "open_comments", 0) and _limit(state, "revision") < _signal(state, "max_revisions", 2):
        return "revision"
    return "humanization"


def after_integrity(state: ResearchState) -> str:
    if _signal(state, "passed"):
        return "gate_final"
    if _limit(state, "integrity") > MAX_INTEGRITY_ROUNDS:
        return "gate_integrity"  # automatic repair did not work, so a person decides
    return "correction" if _signal(state, "citation_issues") else "revision"


def after_gate(gate: str):
    def route(state: ResearchState) -> str:
        redo, proceed = GATES[gate]
        return proceed if accepted(state, gate) else redo

    return route


def after_integrity_gate(state: ResearchState) -> str:
    """A failed check can be repeated or repaired, never skipped."""
    return "integrity" if accepted(state, "integrity") else "revision"


def after_final_gate(state: ResearchState) -> str:
    if not accepted(state, "final"):
        return "revision"
    return "integrity" if _signal(state, "changed") else "export"
