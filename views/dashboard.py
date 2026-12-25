"""Page 1: Dashboard."""
from textwrap import shorten

import streamlit as st
from sqlalchemy import select

from database.models import ApprovalRequest, ExecutionEvent, NotificationDelivery, Project
from database.schema import session_scope
from monitoring.progress_tracker import snapshot
from views import common


def render() -> None:
    st.title("Dashboard")

    @st.fragment(run_every=10)
    def overview() -> None:
        with session_scope() as session:
            projects = list(session.scalars(select(Project).where(Project.archived.is_(False)).order_by(Project.updated_at.desc())))
            approvals = {a.project_id for a in session.scalars(select(ApprovalRequest).where(ApprovalRequest.status == "pending"))}
            states = {p.id: snapshot(session, p.id) for p in projects[:20]}
            events = list(session.scalars(select(ExecutionEvent).order_by(ExecutionEvent.timestamp.desc()).limit(8)))
            messages = list(session.scalars(select(NotificationDelivery).order_by(NotificationDelivery.id.desc()).limit(8)))
        for column, (label, value) in zip(st.columns(4), (
                ("Projects", len(projects)), ("Active", sum(p.status in {"queued", "running", "waiting_approval"} for p in projects)),
                ("Completed", sum(p.status == "completed" for p in projects)), ("Waiting for you", len(approvals)))):
            column.metric(label, value, border=True)
        if not projects:
            st.info("Welcome. Create your first project on the Projects page.")
            return
        st.subheader("Research progress")
        for p in projects[:20]:
            state = states[p.id]
            with st.container(border=True):
                left, right = st.columns([3, 2], vertical_alignment="center")
                left.markdown(f"**{p.title}** &nbsp; {common.badge(p.status)}  \n{p.id} · {state['current_stage'] or 'Not started'}")
                right.progress(state["percent"] / 100, f"{state['percent']}% complete")
        left, right = st.columns(2)
        left.subheader("Recent activity")
        for e in events:
            left.markdown(f"**{e.agent_name or e.event_type.replace('_', ' ').capitalize()}** · {e.project_id}  \n{shorten(e.message, 160, placeholder=' …')}  \n:gray[{common.when(e.timestamp)}]")
        if not events:
            left.caption("Nothing yet.")
        right.subheader("Recent notifications")
        for n in messages:
            right.markdown(f"{n.subject.removeprefix('ResearchAgent AI: ')} · {n.channel} {common.badge(n.status)}  \n:gray[{common.when(n.sent_at or n.created_at)}]")
        if not messages:
            right.caption("Nothing yet.")

    overview()
    if project_id := st.session_state.get("project_id"):
        common.approval_panel(project_id)
