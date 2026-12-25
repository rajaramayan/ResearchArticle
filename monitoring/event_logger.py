"""Structured execution events. Each event also queues its notifications in the same transaction."""
from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import ExecutionEvent, new_id
from services.security import redact

EVENT_TYPES = {
    "PROJECT_STARTED", "AGENT_STARTED", "AGENT_PROGRESS", "AGENT_COMPLETED", "MILESTONE_COMPLETED",
    "APPROVAL_REQUIRED", "APPROVAL_GRANTED", "APPROVAL_REJECTED", "AGENT_FAILED", "RETRY_STARTED",
    "WORKFLOW_PAUSED", "WORKFLOW_RESUMED", "WORKFLOW_CANCELLED", "WORKFLOW_FAILED", "BUDGET_WARNING",
    "HUMANIZATION_COMPLETED", "INTEGRITY_CHECK_COMPLETED", "PROJECT_COMPLETED",
}


def log_event(session: Session, project_id: str, event_type: str, message: str = "", *, agent: str = "",
              status: str = "", duration: float | None = None, tokens: int | None = None,
              error: dict[str, Any] | None = None, retry_count: int = 0,
              data: dict[str, Any] | None = None, dedupe_key: str | None = None) -> ExecutionEvent:
    """Store an event. A repeated dedupe_key returns the first event and sends nothing."""
    if event_type not in EVENT_TYPES:
        raise ValueError(f"Unknown event type {event_type}")
    key = dedupe_key or new_id()
    existing = session.scalar(select(ExecutionEvent).where(ExecutionEvent.dedupe_key == key))
    if existing:
        return existing
    if error:
        error = {k: redact(v) if isinstance(v, str) else v for k, v in error.items()}
    event = ExecutionEvent(project_id=project_id, event_type=event_type, message=redact(message),
                           agent_name=agent, status=status, execution_duration=duration, token_usage=tokens,
                           error_details=error, retry_count=retry_count, data=data or {}, dedupe_key=key)
    session.add(event)
    session.flush()
    from notifications.notification_manager import enqueue_for_event

    enqueue_for_event(session, event)
    return event
