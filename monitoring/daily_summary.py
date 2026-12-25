"""Daily progress report built from stored events. At most one per project and reporting day."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from config import get_settings
from database.models import (
    DailySummary, ExecutionEvent, NotificationPreference, Project, utcnow,
)
from database.schema import session_scope
from monitoring.cost_monitor import usage_report
from monitoring.progress_tracker import snapshot
from notifications.notification_manager import enqueue

CATCH_UP = timedelta(hours=12)


def last_scheduled(now: datetime, daily_time: str, timezone: str) -> tuple[date, datetime, datetime]:
    """The latest report moment that has passed: (reporting day, period start, period end)."""
    zone = ZoneInfo(timezone)
    local = now.astimezone(zone)
    at = time.fromisoformat(daily_time)
    end = datetime.combine(local.date(), at, tzinfo=zone)
    if end > local:
        end = datetime.combine(local.date() - timedelta(days=1), at, tzinfo=zone)
    start = datetime.combine(end.date() - timedelta(days=1), at, tzinfo=zone)
    return end.date(), start, end


def run_due_summaries(now: datetime | None = None) -> int:
    """Create every summary that is due. Safe to call often and from several workers."""
    now = now or utcnow()
    created = 0
    with session_scope() as session:
        preferences = {p.user_id: p for p in session.scalars(select(NotificationPreference))}
        projects = [(p.id, p.user_id) for p in session.scalars(select(Project).where(
            Project.archived.is_(False), Project.status != "draft"))]
    for project_id, user_id in projects:
        preference = preferences.get(user_id)
        if preference is None or not preference.daily_summary:
            continue
        day, start, end = last_scheduled(now, preference.daily_time, preference.timezone)
        if now - end > CATCH_UP:
            continue  # too old to be useful after a long outage
        try:
            with session_scope() as session:
                created += _create(session, project_id, preference, day, start, end)
        except IntegrityError:
            continue  # another worker created it
    return created


def _create(session: Session, project_id: str, preference: NotificationPreference, day: date,
            start: datetime, end: datetime) -> bool:
    project = session.get(Project, project_id)
    if project is None or project.created_at >= end:
        return False
    if project.completed_at and project.status == "completed" and project.completed_at < start:
        return False  # its completion was already reported
    if session.scalar(select(DailySummary.id).where(DailySummary.project_id == project_id,
                                                    DailySummary.period_date == day)):
        return False
    content = build_summary(session, project_id, start, end)
    session.add(DailySummary(project_id=project_id, period_date=day, period_start=start, period_end=end, content=content))
    session.flush()
    subject = f"ResearchAgent AI – Daily Progress Report, {day:%d %B %Y}"
    messages = {}
    if preference.telegram and preference.daily_telegram:
        messages["telegram"] = (subject, render(content, detailed=False))
    if preference.email and preference.daily_email:
        messages["email"] = (subject, render(content, detailed=True))
    enqueue(session, user_id=project.user_id, project_id=project_id, dedupe_key=f"daily:{project_id}:{day}",
            category="daily_summary", messages=messages)
    return True


def build_summary(session: Session, project_id: str, start: datetime, end: datetime) -> dict[str, Any]:
    state = snapshot(session, project_id)
    events = list(session.scalars(select(ExecutionEvent).where(
        ExecutionEvent.project_id == project_id, ExecutionEvent.timestamp >= start, ExecutionEvent.timestamp < end)
        .order_by(ExecutionEvent.timestamp)))
    of = lambda *kinds: [e for e in events if e.event_type in kinds]  # noqa: E731
    failures = of("AGENT_FAILED", "WORKFLOW_FAILED")
    usage = usage_report(session, project_id, start, end)
    if state["status"] == "completed":
        upcoming = []
    elif state["approvals"]:
        upcoming = [f"Waiting for your decision: {a}" for a in state["approvals"]]
    else:
        upcoming = (state["failed"] + state["running"] + state["pending"])[:3]
    return {
        "project_id": project_id, "title": state["title"], "status": state["status"], "percent": state["percent"],
        "current_stage": state["current_stage"], "completed": state["completed"], "running": state["running"],
        "pending": state["pending"], "failed": state["failed"], "approvals": state["approvals"],
        "tasks_today": [f"{e.agent_name}: {e.message}" for e in of("AGENT_COMPLETED")],
        "milestones": [e.message for e in of("MILESTONE_COMPLETED")],
        "findings": [f for e in of("AGENT_COMPLETED") for f in e.data.get("findings", [])][:8],
        "errors": [(e.error_details or {}).get("description", e.message) for e in failures],
        "recovery": [(e.error_details or {}).get("recovery", "") for e in failures if e.error_details],
        "next": upcoming, "usage": usage, "activity": bool(events),
        "period": [start.isoformat(), end.isoformat()],
    }


def render(c: dict[str, Any], detailed: bool) -> str:
    def block(title: str, items: list[str], empty: str = "None") -> list[str]:
        return ["", f"{title}:"] + ([f"- {i}" for i in items] if items else [empty])

    limit = 160
    short = (lambda items: [i if len(i) <= limit else i[:limit] + "…" for i in items]) if not detailed else (lambda i: i)
    lines = [f"Project: {c['title']}", f"Project ID: {c['project_id']}",
             f"Status: {c['status'].replace('_', ' ')}", f"Overall progress: {c['percent']}%"]
    if c["status"] == "completed":
        lines.append("This project has finished.")
    if not c["activity"]:
        lines += ["", "No activity was recorded in this period."]
    lines += block("Completed today", short(c["tasks_today"]))
    if c["status"] != "completed":
        lines += ["", f"Current stage: {c['current_stage'] or 'Not started'}"]
        lines += block("Pending approvals", c["approvals"])
    lines += block("Errors", short(c["errors"]))
    if c["status"] != "completed":
        lines += block("Next activities", c["next"])
    if detailed:
        lines += block("Milestones reached", c["milestones"]) + block("Important findings", c["findings"])
        lines += block("Recovery actions", c["recovery"])
        lines += block("Stages completed", c["completed"]) + block("Active stages", c["running"])
        lines += block("Pending stages", c["pending"]) + block("Failed stages", c["failed"])
    usage = c["usage"]
    cost = f"${usage['cost_usd']:.2f}" + (" (some calls have no price)" if usage["unpriced_calls"] else "")
    lines += ["", f"API calls: {usage['calls']} · Tokens: {usage['total_tokens']:,} · Estimated cost: {cost}",
              f"Dashboard: {get_settings().dashboard_url}"]
    return "\n".join(lines)
