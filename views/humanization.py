"""Page 10: Academic language refinement."""
import streamlit as st

from database.models import RevisionRecord
from database.schema import session_scope
from views import common
from views.revision import compare, decision_buttons
from services.database_service import rows
from services.manuscript import TITLES


def render() -> None:
    st.title("Language Refinement")
    project_id = common.current_project()
    active = common.is_active(project_id)
    st.caption("This step improves readability. Numbers, citations, equations and tables are compared by software and must stay identical.")
    with session_scope() as session:
        records = rows(session, RevisionRecord, project_id, RevisionRecord.kind == "humanization", order=RevisionRecord.id.desc())
    if not records:
        st.info("The language refinement agent has not run yet.")
        return
    by_id = {r.id: r for r in records}
    record = by_id[st.selectbox("Section", list(by_id), format_func=lambda i: f"{TITLES[by_id[i].section_key]} · {by_id[i].status} · {common.when(by_id[i].created_at)}")]
    decision_buttons(project_id, record, active)
    compare(record, "Original", "Refined")
