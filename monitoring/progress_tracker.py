"""Stage status and progress calculated from stored records only."""
from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from database.models import (
    AgentExecution, ApprovalRequest, ExecutionEvent, Project, WorkflowStage, utcnow,
)
from monitoring.cost_monitor import usage_report
from orchestration.stages import BY_KEY, ORDER, STAGES

MIN_HISTORY = 3


def reset_stages(session: Session, project_id: str, from_stage: str = "planning") -> None:
    """Mark a stage and everything after it as pending, creating rows when needed."""
    existing = {s.stage: s for s in session.scalars(select(WorkflowStage).where(WorkflowStage.project_id == project_id))}
    start = ORDER.index(from_stage)
    for index, key in enumerate(ORDER):
        row = existing.get(key)
        if row is None:
            session.add(WorkflowStage(project_id=project_id, stage=key))
        elif index >= start:
            row.status, row.started_at, row.completed_at = "pending", None, None
    session.flush()


def set_stage(session: Session, project_id: str, stage: str, status: str) -> None:
    row = session.scalar(select(WorkflowStage).where(WorkflowStage.project_id == project_id, WorkflowStage.stage == stage))
    if row is None:
        reset_stages(session, project_id, "export")
        row = session.scalar(select(WorkflowStage).where(WorkflowStage.project_id == project_id, WorkflowStage.stage == stage))
    row.status = status
    if status == "running":
        row.started_at, row.completed_at = utcnow(), None
        session.get(Project, project_id).current_stage = stage
        # Going back to a content stage means everything after it must be produced again. Loops between
        # verification, review and revision only invalidate the final check and documents.
        early = ORDER.index(stage) < ORDER.index("verification")
        later = [s for s in ORDER[ORDER.index(stage) + 1:] if early or s in ("integrity", "export")]
        for other in session.scalars(select(WorkflowStage).where(
                WorkflowStage.project_id == project_id, WorkflowStage.stage.in_(later),
                WorkflowStage.status != "pending")):
            other.status, other.completed_at = "pending", None
    elif status == "completed":
        row.completed_at = utcnow()


def snapshot(session: Session, project_id: str) -> dict[str, Any]:
    project = session.get(Project, project_id)
    status = {s.stage: s for s in session.scalars(select(WorkflowStage).where(WorkflowStage.project_id == project_id))}
    stages = [{"key": s.key, "title": s.title, "agent": s.agent, "weight": s.weight,
               "status": status[s.key].status if s.key in status else "pending",
               "started_at": status[s.key].started_at if s.key in status else None,
               "completed_at": status[s.key].completed_at if s.key in status else None} for s in STAGES]
    done = sum(s["weight"] for s in stages if s["status"] in {"completed", "skipped"})
    by_status = lambda value: [s["title"] for s in stages if s["status"] == value]  # noqa: E731
    pending = list(session.scalars(select(ApprovalRequest).where(
        ApprovalRequest.project_id == project_id, ApprovalRequest.status == "pending")))
    return {
        "project_id": project_id, "title": project.title, "status": project.status,
        "percent": 100 if project.status == "completed" else round(100 * done / sum(s.weight for s in STAGES)),
        "stages": stages, "current_stage": BY_KEY[project.current_stage].title if project.current_stage else None,
        "completed": by_status("completed"), "running": by_status("running"), "pending": by_status("pending"),
        "failed": by_status("failed"), "approvals": [a.title for a in pending],
        "started_at": project.started_at,
        "last_activity": session.scalar(select(func.max(ExecutionEvent.timestamp))
                                        .where(ExecutionEvent.project_id == project_id)),
        "eta_seconds": estimate_remaining(session, stages) if project.status == "running" else None,
        "usage": usage_report(session, project_id),
    }


def estimate_remaining(session: Session, stages: list[dict[str, Any]]) -> float | None:
    """Average past duration of the remaining stages. None unless every one has enough history."""
    total = 0.0
    for stage in stages:
        if stage["status"] in {"completed", "skipped"}:
            continue
        count, average = session.execute(select(func.count(), func.avg(AgentExecution.duration_seconds)).where(
            AgentExecution.agent == stage["agent"], AgentExecution.status == "completed")).one()
        if count < MIN_HISTORY:
            return None
        total += float(average)
    return total
