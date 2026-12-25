"""Turns execution events into outbox rows, one per enabled channel."""
from __future__ import annotations

from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from config import get_settings
from database.models import ExecutionEvent, NotificationDelivery, Project
from notifications.notification_preferences import CHANNELS
from services.database_service import get_preferences

# event type -> (preference column, heading)
ROUTES = {
    "PROJECT_STARTED": ("milestone_alerts", "Research started"),
    "AGENT_COMPLETED": ("individual_agent_completion", "Agent completed"),
    "MILESTONE_COMPLETED": ("milestone_alerts", "Milestone reached"),
    "APPROVAL_REQUIRED": ("approval_alerts", "Your approval is needed"),
    "AGENT_FAILED": ("error_alerts", "Agent error"),
    "WORKFLOW_FAILED": ("error_alerts", "Workflow stopped"),
    "BUDGET_WARNING": ("error_alerts", "Budget warning"),
    "PROJECT_COMPLETED": ("final_completion_alerts", "Research completed"),
}


def enqueue(session: Session, *, user_id: int, project_id: str | None, dedupe_key: str, category: str,
            messages: dict[str, tuple[str, str]]) -> int:
    """Queue one message per channel. A repeated dedupe_key adds nothing."""
    added = 0
    for channel, (subject, body) in messages.items():
        if session.scalar(select(NotificationDelivery.id).where(
                NotificationDelivery.dedupe_key == dedupe_key, NotificationDelivery.channel == channel)):
            continue
        session.add(NotificationDelivery(user_id=user_id, project_id=project_id, dedupe_key=dedupe_key,
                                         channel=channel, category=category, subject=subject[:300], body=body))
        added += 1
    session.flush()
    return added


def enqueue_for_event(session: Session, event: ExecutionEvent) -> int:
    route = ROUTES.get(event.event_type)
    if not route or event.data.get("notify") is False:
        return 0
    project = session.get(Project, event.project_id)
    if project is None:
        return 0
    column, heading = route
    preferences = get_preferences(session, project.user_id)
    if not getattr(preferences, column):
        return 0
    subject = f"ResearchAgent AI: {heading}"
    body = event_text(project, event, preferences.timezone)
    messages = {c: (subject, body) for c in CHANNELS if getattr(preferences, c)}
    return enqueue(session, user_id=project.user_id, project_id=project.id, dedupe_key=f"event:{event.event_id}",
                   category=column, messages=messages)


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "not recorded"
    minutes, rest = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} h {minutes} min"
    return f"{minutes} min {rest} s" if minutes else f"{seconds:.1f} s"


def event_text(project: Project, event: ExecutionEvent, timezone: str) -> str:
    stamp = event.timestamp.astimezone(ZoneInfo(timezone)).strftime("%d %B %Y, %H:%M %Z")
    lines = [f"Project: {project.title}", f"Project ID: {project.id}"]
    if event.agent_name:
        lines.append(f"Agent: {event.agent_name}")
    if event.event_type == "AGENT_COMPLETED":
        lines.append(f"Duration: {format_duration(event.execution_duration)}")
        lines.append(f"Output: {event.message}")
        if event.data.get("next_stage"):
            lines.append(f"Next stage: {event.data['next_stage']}")
    elif event.event_type == "AGENT_FAILED":
        error = event.error_details or {}
        lines += [f"Category: {error.get('category', 'unknown')}", f"Error: {error.get('description', event.message)}",
                  f"Retry count: {event.retry_count}", f"Recovery: {error.get('recovery', 'none')}"]
    else:
        lines.append(event.message)
    for label, url in (event.data.get("links") or {}).items():
        lines.append(f"{label}: {url}")
    lines += [f"Time: {stamp}", f"Dashboard: {get_settings().dashboard_url}"]
    return "\n".join(lines)
