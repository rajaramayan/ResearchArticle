"""Shared interface parts."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator
from zoneinfo import ZoneInfo

import streamlit as st
from sqlalchemy import select

from database.models import ApprovalRequest, Project
from database.schema import session_scope
from orchestration import approval_manager
from services.database_service import default_user, get_preferences
from services.manuscript import CITATION
from workers import job_queue

STATUS = {"draft": ("Draft", "gray"), "queued": ("Queued", "blue"), "running": ("Running", "blue"), "waiting_approval": ("Waiting for you", "orange"),
          "failed": ("Stopped by an error", "red"), "cancelled": ("Stopped", "gray"), "completed": ("Completed", "green"),
          "pending": ("Pending", "gray"), "skipped": ("Not needed", "gray"), "verified": ("Verified", "green"),
          "partially_verified": ("Partially verified", "orange"), "unverified": ("Unverified", "orange"), "incomplete": ("Incomplete", "red"),
          "supported": ("Supported by literature", "green"), "hypothesis": ("Hypothesis", "orange"), "open": ("Open", "orange"),
          "addressed": ("Addressed", "green"), "unresolved": ("Unresolved", "red"), "superseded": ("Closed", "gray"),
          "sent": ("Sent", "green"), "sending": ("Sending", "blue"), "not_configured": ("Not configured", "gray"), "unknown": ("Unknown", "orange")}


def badge(status: str) -> str:
    text, colour = STATUS.get(status, (status.replace("_", " ").capitalize(), "gray"))
    return f":{colour}-badge[{text}]"


@contextmanager
def show_errors() -> Iterator[None]:
    """Expected problems become messages instead of a crash page."""
    try:
        yield
    except ValueError as exc:
        st.error(str(exc))


def done(message: str) -> None:
    """Show a message after the page reloads."""
    st.session_state["flash"] = message
    st.rerun()


@st.cache_data(ttl=30)
def timezone() -> str:
    with session_scope() as session:
        return get_preferences(session, default_user(session).id).timezone


def when(value: datetime | None) -> str:
    return value.astimezone(ZoneInfo(timezone())).strftime("%d %b %Y, %H:%M") if value else "–"


def project_selector() -> None:
    with session_scope() as session:
        projects = {p.id: p.title for p in session.scalars(select(Project).where(Project.archived.is_(False)).order_by(Project.updated_at.desc()))}
        online = job_queue.worker_online(session)
    with st.sidebar:
        if projects:
            if st.session_state.get("project_id") not in projects:
                st.session_state["project_id"] = next(iter(projects))
            chosen = st.selectbox("Project", list(projects), index=list(projects).index(st.session_state["project_id"]),
                                  format_func=lambda i: f"{i} · {projects[i]}")
            st.session_state["project_id"] = chosen
        if not online:
            st.warning("The background worker is not running. Start it with `python -m workers.agent_worker`.")
    if message := st.session_state.pop("flash", None):
        st.toast(message)


def current_project() -> str:
    """The selected project, or stop the page with guidance."""
    project_id = st.session_state.get("project_id")
    with session_scope() as session:
        if not project_id or session.get(Project, project_id) is None:
            st.info("Create a project on the Projects page first.")
            st.stop()
    return project_id


def is_active(project_id: str) -> bool:
    with session_scope() as session:
        active = approval_manager.is_active(session, project_id)
    if active:
        st.info("The workflow is running. Editing is available again when it pauses or finishes.")
    return active


def approval_panel(project_id: str, *gates: str) -> None:
    """Pending decisions, optionally only for the given gates."""
    with session_scope() as session:
        query = select(ApprovalRequest).where(ApprovalRequest.project_id == project_id, ApprovalRequest.status == "pending")
        requests = list(session.scalars(query.where(ApprovalRequest.gate.in_(gates)) if gates else query))
    for request in requests:
        with st.container(border=True):
            st.subheader(f"Decision needed: {request.title}")
            with st.expander("What you are deciding on", expanded=not gates):
                st.markdown(readable(request.summary))
            feedback = st.text_area("Instructions (required for Request revision)", key=f"feedback{request.id}")
            columns = st.columns(4)
            for column, (decision, label, help_) in zip(columns, (
                    ("approve", "Approve", "Accept this and move on."),
                    ("continue", "Continue", "Move on without marking this as approved."),
                    ("revise", "Request revision", "Run the agent again with your instructions."),
                    ("reject", "Reject", "Discard this version and ask for a different one."))):
                if column.button(label, key=f"{decision}{request.id}", help=help_, width="stretch", type="primary" if decision == "approve" else "secondary"):
                    with show_errors():
                        approval_manager.decide(request.id, decision, feedback)
                        done("Your decision was saved. The workflow will continue.")


def readable(text: str) -> str:
    """Citation tokens as plain labels and no accidental LaTeX."""
    return CITATION.sub(lambda m: "[" + m.group(1).replace("@", "").replace(";", ",") + "]", text)


def lines(text: str) -> list[str]:
    return [line.strip(" -\t") for line in text.splitlines() if line.strip(" -\t")]


def submit(project_id: str, kind: str, payload: dict[str, Any] | None = None) -> None:
    with session_scope() as session:
        job_queue.submit(session, project_id, kind, payload)


def job_status(project_id: str, *kinds: str) -> None:
    from database.models import Job

    with session_scope() as session:
        jobs = list(session.scalars(select(Job).where(Job.project_id == project_id, Job.kind.in_(kinds)).order_by(Job.created_at.desc()).limit(3)))
    for job in jobs:
        if job.status in ("queued", "running"):
            left, right = st.columns([5, 1], vertical_alignment="center")
            left.info(f"Task {job.status}: {job.kind}. Refresh to see the result.")
            right.button("Refresh", key=f"refresh{job.id}", width="stretch")
        elif job.status == "failed" and job is jobs[0]:
            st.error(f"The last task failed: {job.error}")
