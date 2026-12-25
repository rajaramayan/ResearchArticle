"""Page 2: Create and manage research projects."""
import streamlit as st

from database.models import Project, ResearchNote
from database.schema import session_scope
from orchestration import approval_manager
from orchestration.stages import STAGES
from views import common
from services import database_service as db
from services.citations import STYLES

DOMAINS = ["Computer Science", "Artificial Intelligence", "Machine Learning", "Cybersecurity", "Medical and Health Sciences", "Engineering",
           "Information Technology", "Data Science", "Social Sciences"]
TYPES = ["Experimental", "Computational", "Quantitative", "Qualitative", "Mixed methods", "Systematic review", "Case study", "Theoretical"]
MODES = {"guided": "Guided: ask me before each important step", "autonomous": "Autonomous: run by itself and notify me"}


def form(key: str, p: Project | None = None) -> dict | None:
    get = lambda name, default="": getattr(p, name) if p else default  # noqa: E731
    with st.form(key):
        title = st.text_input("Project title", get("title"), max_chars=500)
        topic = st.text_area("Research topic", get("topic"), help="What do you want to investigate?")
        left, right = st.columns(2)
        domains = DOMAINS if get("domain", DOMAINS[0]) in DOMAINS else [get("domain"), *DOMAINS]
        domain = left.selectbox("Research domain", domains, domains.index(get("domain", DOMAINS[0])), accept_new_options=True, help="Choose one or type your own.")
        types = TYPES if get("research_type", TYPES[0]) in TYPES else [get("research_type"), *TYPES]
        research_type = right.selectbox("Research type", types, types.index(get("research_type", TYPES[0])))
        description = st.text_area("Description (optional)", get("description"))
        objectives = st.text_area("Objectives (optional)", get("initial_objectives"), help="Leave empty to let the planning agent propose them.")
        left, right = st.columns(2)
        venue = left.text_input("Target journal or conference (optional)", get("target_venue"))
        language = right.text_input("Academic language", get("language", "English (UK)"))
        style = left.selectbox("Citation style", STYLES, STYLES.index(get("citation_style", "APA")))
        mode = right.radio("Research mode", list(MODES), list(MODES).index(get("mode", "guided")), format_func=MODES.get)
        with st.expander("Limits"):
            final = st.checkbox("Always ask me before creating the final documents", get("require_final_approval", True))
            cycles = st.number_input("Maximum review and revision cycles", 0, 5, get("max_revision_cycles", 2))
            a, b = st.columns(2)
            warning = a.number_input("Warn me at this API cost (USD)", min_value=0.0, value=get("budget_warning_usd", None), placeholder="No warning")
            limit = b.number_input("Stop at this API cost (USD)", min_value=0.0, value=get("budget_limit_usd", None), placeholder="No limit")
        if st.form_submit_button("Save changes" if p else "Create project", type="primary"):
            return dict(title=title, topic=topic, domain=domain or "", research_type=research_type, description=description, initial_objectives=objectives,
                        target_venue=venue, language=language or "English (UK)", citation_style=style, mode=mode, require_final_approval=final,
                        max_revision_cycles=int(cycles), budget_warning_usd=warning, budget_limit_usd=limit)
    return None


def render() -> None:
    st.title("Projects")
    create, manage = st.tabs(["New project", "Manage project"])
    with create, common.show_errors():
        values = form("create")
        if values:
            st.session_state["project_id"] = db.create_project(**values)
            common.done("Project created. Open Manage project to start the research.")
    with manage:
        if st.session_state.get("project_id"):
            manage_project(st.session_state["project_id"])
        else:
            st.caption("No project selected.")
        archived()


def manage_project(project_id: str) -> None:
    with session_scope() as session:
        p = db.require_project(session, project_id)
        notes = db.rows(session, ResearchNote, project_id)
    st.markdown(f"### {p.id} · {p.title} &nbsp; {common.badge(p.status)}")
    with common.show_errors():
        controls(p)
    common.approval_panel(project_id)
    with st.expander("Edit project details"):
        if p.status in {"queued", "running"}:
            st.caption("Details can be edited when the workflow is not running.")
        else:
            with common.show_errors():
                values = form("edit", p)
                if values:
                    if not values["title"].strip() or not values["topic"].strip():
                        raise ValueError("A project needs a title and a research topic.")
                    if values["citation_style"] != p.citation_style:
                        values["layout"] = {}
                    db.update_project(project_id, **values)
                    common.done("Project saved.")
    with st.expander(f"Research notes ({len(notes)})"):
        st.caption("Facts you confirm here are given to the agents and count as evidence in the integrity check.")
        for note in notes:
            left, right = st.columns([6, 1])
            left.write(note.text)
            if right.button("Remove", key=f"note{note.id}"):
                with session_scope() as session:
                    session.delete(session.get(ResearchNote, note.id))
                common.done("Note removed.")
        with st.form("note", clear_on_submit=True):
            text = st.text_area("New note")
            if st.form_submit_button("Add note") and text.strip():
                with session_scope() as session:
                    session.add(ResearchNote(project_id=project_id, text=text.strip()))
                common.done("Note added.")
    with st.expander("Duplicate, archive or delete"), common.show_errors():
        left, right = st.columns(2)
        if left.button("Duplicate project", help="Copies the details, papers, notes and datasets.", width="stretch"):
            st.session_state["project_id"] = db.duplicate_project(project_id)
            common.done("Project duplicated.")
        if right.button("Archive project", width="stretch"):
            db.set_archived(project_id, True)
            common.done("Project archived.")
        confirmation = st.text_input(f"To delete this project permanently, type {project_id}")
        if st.button("Delete permanently", disabled=confirmation != project_id):
            db.delete_project(project_id, confirmation)
            st.session_state.pop("project_id", None)
            common.done("Project deleted.")


def controls(p: Project) -> None:
    if p.status in {"queued", "running"}:
        if st.button("Stop workflow", help="Stops after the current step. You can continue later."):
            approval_manager.stop_run(p.id)
            common.done("The workflow will stop after the current step.")
        return
    if p.status == "draft":
        st.caption("Upload your own papers and datasets first if you have them. Starting uses your Claude API credit.")
        if st.button("Start research", type="primary"):
            approval_manager.start_run(p.id)
            common.done("The research has started.")
        return
    if p.status in {"failed", "cancelled"} and st.button("Continue from the last finished step", type="primary"):
        approval_manager.continue_run(p.id)
        common.done("The workflow will continue.")
    with st.expander("Run again from a stage"):
        st.caption("Results from earlier stages are kept. Later results are produced again, except sections you have approved.")
        titles = {s.key: s.title for s in STAGES if s.key != "export"}
        stage = st.selectbox("Start at", list(titles), format_func=titles.get)
        if st.button("Start a new run"):
            approval_manager.start_run(p.id, stage)
            common.done("A new run has started.")


def archived() -> None:
    from sqlalchemy import select

    with session_scope() as session:
        items = list(session.scalars(select(Project).where(Project.archived.is_(True))))
    if items:
        with st.expander(f"Archived projects ({len(items)})"):
            for p in items:
                left, right = st.columns([5, 1])
                left.write(f"{p.id} · {p.title}")
                if right.button("Restore", key=f"restore{p.id}"):
                    db.set_archived(p.id, False)
                    common.done("Project restored.")
