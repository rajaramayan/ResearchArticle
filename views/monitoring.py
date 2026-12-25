"""Page 11: Research monitoring."""
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo

import streamlit as st

from database.models import AgentExecution, ExecutionEvent, WorkflowCheckpoint
from database.schema import session_scope
from monitoring.cost_monitor import usage_by_agent, usage_report
from monitoring.progress_tracker import snapshot
from notifications.notification_manager import format_duration
from views import common
from services.database_service import rows


def render() -> None:
    st.title("Research Monitoring")
    project_id = common.current_project()
    common.approval_panel(project_id)

    @st.fragment(run_every=5)
    def live() -> None:
        """Reads the database only, so refreshing never calls Claude."""
        zone = ZoneInfo(common.timezone())
        midnight = datetime.combine(datetime.now(zone).date(), time(), tzinfo=zone).astimezone(timezone.utc)
        with session_scope() as session:
            state = snapshot(session, project_id)
            executions = rows(session, AgentExecution, project_id, order=AgentExecution.id.desc())
            events = list(session.query(ExecutionEvent).filter_by(project_id=project_id).order_by(ExecutionEvent.timestamp.desc()).limit(100))
            agents = usage_by_agent(session, project_id)
            today, overall = usage_report(session, project_id, midnight), usage_report(session)
            checkpoints = rows(session, WorkflowCheckpoint, project_id, order=WorkflowCheckpoint.id.desc())[:50]
        st.markdown(f"### {state['title']} &nbsp; {common.badge(state['status'])}")
        st.progress(state["percent"] / 100, f"{state['percent']}% complete")
        running = next((s for s in state["stages"] if s["status"] == "running"), None)
        details = {"Project ID": project_id, "Current stage": state["current_stage"] or "Not started", "Working now": running["agent"] if running else "No agent",
                   "Started": common.when(state["started_at"]), "Last activity": common.when(state["last_activity"]),
                   "Estimated time left": format_duration(state["eta_seconds"]) if state["eta_seconds"] else "Not enough history"}
        for column, (label, value) in zip([*st.columns(3), *st.columns(3)], details.items()):
            column.markdown(f":gray[{label}]  \n**{value}**")
        stages, log, usage, history = st.tabs(["Stages", "Events", "API usage", "Agent runs"])
        stages.dataframe([{"Stage": s["title"], "Agent": s["agent"], "Status": common.STATUS[s["status"]][0], "Share of progress": f"{s['weight']}%",
                           "Started": common.when(s["started_at"]), "Finished": common.when(s["completed_at"])} for s in state["stages"]], hide_index=True, width="stretch")
        log.dataframe([{"Time": common.when(e.timestamp), "Event": e.event_type.replace("_", " ").capitalize(), "Agent": e.agent_name, "Message": e.message,
                        "Error type": (e.error_details or {}).get("category", ""), "Retries": e.retry_count} for e in events], hide_index=True, width="stretch")
        with usage:
            show = lambda u: {"Calls": u["calls"], "Input tokens": u["input_tokens"], "Output tokens": u["output_tokens"], "Total tokens": u["total_tokens"],  # noqa: E731
                              "Estimated cost (USD)": round(u["cost_usd"], 4), "Calls without a price": u["unpriced_calls"]}
            st.dataframe([{"Period": "This project today", **show(today)}, {"Period": "This project in total", **show(state["usage"])},
                          {"Period": "All projects in total", **show(overall)}], hide_index=True, width="stretch")
            if agents:
                st.dataframe([{"Agent": a["agent"], "Model": a["model"], "Calls": a["calls"], "Input tokens": a["input_tokens"], "Output tokens": a["output_tokens"],
                               "Estimated cost (USD)": None if a["cost_usd"] is None else round(a["cost_usd"], 4)} for a in agents], hide_index=True, width="stretch")
            st.caption("Costs are estimates from the price list in your configuration.")
        with history:
            st.dataframe([{"Agent": e.agent, "Status": e.status, "Attempt": e.attempt, "Duration": format_duration(e.duration_seconds), "Tokens": e.tokens,
                           "Output": e.summary or e.error, "Started": common.when(e.created_at)} for e in executions[:100]], hide_index=True, width="stretch")
            with st.expander("Workflow checkpoints and decisions"):
                st.dataframe([{"Time": common.when(c.created_at), "Step": c.node, "Reported": str(c.state.get("signals", {})), "Decisions": str(c.state.get("decision", {}))}
                              for c in checkpoints], hide_index=True, width="stretch")

    live()
