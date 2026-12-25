"""Page 7: Manuscript writing."""
import streamlit as st

from agents.paper_writer import save_section
from database.models import ManuscriptSection, Paper
from database.schema import session_scope
from views import common
from services.database_service import require_project, rows
from services.citations import Citations
from services.manuscript import DERIVED, cited_numbers, word_count


def render() -> None:
    st.title("Manuscript Writing")
    project_id = common.current_project()
    common.approval_panel(project_id, "structure")
    active = common.is_active(project_id)
    common.job_status(project_id, "section", "references")
    with session_scope() as session:
        sections = rows(session, ManuscriptSection, project_id, order=ManuscriptSection.position)
        papers = {p.number: p for p in rows(session, Paper, project_id)}
        style = require_project(session, project_id).citation_style
    if not sections:
        st.info("The manuscript starts after the outline stage of the workflow.")
        return
    by_key = {s.key: s for s in sections}
    label = lambda k: by_key[k].title + (" · approved" if by_key[k].approved else "" if by_key[k].content or k in DERIVED else " · empty")  # noqa: E731
    key = st.selectbox("Section", list(by_key), format_func=label)
    section = by_key[key]
    if key == "references":
        text = "\n\n".join(s.content for s in sections)
        for entry in Citations(style, text, papers).reference_list() or ["No papers are cited yet."]:
            st.markdown(entry)
        if st.button("Check references now", disabled=active):
            common.submit(project_id, "references")
            common.done("The reference check was queued.")
        return
    if key in DERIVED:
        st.caption("This section comes from the approved plan. Edit it on the Gaps and Objectives page.")
        st.markdown(section.content or "Empty")
        return
    if section.outline:
        with st.expander("Outline"):
            st.markdown(section.outline)
    preview, edit = st.tabs(["Preview", "Edit"])
    with preview:
        st.markdown(common.readable(section.content) or "This section is empty.")
        st.caption(f"{word_count(section.content)} words, {len(cited_numbers(section.content))} papers cited")
    with edit:
        st.caption("Cite papers with their number, for example [@P3] or [@P3; @P7]. Place results with {{table:4}} or {{figure:5}}.")
        locked = active or section.approved
        content = st.text_area("Text", section.content, height=420, key=f"text{section.id}{hash(section.content)}", disabled=locked)
        if st.button("Save section", disabled=locked, type="primary"):
            with session_scope() as session:
                save_section(session, project_id, key, content, "manual")
            common.done("Section saved.")
    instructions = st.text_input("Instructions for the writing agent (optional)", key=f"instructions{key}")
    left, right = st.columns(2)
    if left.button("Regenerate section" if section.content else "Generate section", disabled=active or section.approved, width="stretch"):
        common.submit(project_id, "section", {"section": key, "feedback": instructions})
        common.done("The section was queued for writing.")
    if right.button("Remove approval" if section.approved else "Approve section", disabled=active or not section.content, width="stretch",
                    help="Agents do not change approved sections."):
        with session_scope() as session:
            session.get(ManuscriptSection, section.id).approved = not section.approved
        common.done("Approval changed.")
