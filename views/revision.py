"""Page 9: Manuscript revision."""
import streamlit as st

from agents.revision_agent import response_document
from database.models import ReviewerComment, RevisionRecord
from database.schema import session_scope
from views import common
from services.database_service import rows
from services.document_service import response_docx
from services.manuscript import TITLES
from services.revisions import restore

KINDS = {"revision": "Review revision", "correction": "Citation correction", "manual": "Your edit", "draft": "New draft"}


def compare(record: RevisionRecord, left_title: str, right_title: str) -> None:
    left, right = st.columns(2)
    left.markdown(f"**{left_title}**")
    left.markdown(common.readable(record.original) or "Empty")
    right.markdown(f"**{right_title}**")
    right.markdown(common.readable(record.revised))


def decision_buttons(project_id: str, record: RevisionRecord, active: bool) -> None:
    left, right = st.columns(2)
    for column, label, accept in ((left, "Accept change", True), (right, "Restore original", False)):
        if column.button(label, key=f"{label}{record.id}", disabled=active or record.status in ("accepted", "rejected"), width="stretch"):
            with common.show_errors():
                restore(project_id, record.id, accept)
                common.done("Change accepted." if accept else "The original text was restored.")


def render() -> None:
    st.title("Manuscript Revision")
    project_id = common.current_project()
    common.approval_panel(project_id, "final", "integrity")
    active = common.is_active(project_id)
    with session_scope() as session:
        records = rows(session, RevisionRecord, project_id, RevisionRecord.kind != "humanization", RevisionRecord.original != "", order=RevisionRecord.id.desc())
        unresolved = rows(session, ReviewerComment, project_id, ReviewerComment.status == "unresolved")
        letter = response_document(session, project_id)
    if unresolved:
        with st.expander(f"Unresolved comments ({len(unresolved)})"):
            for c in unresolved:
                st.markdown(f"- **{TITLES.get(c.section_key, 'General')}:** {c.comment} {c.response}")
    if "### Comment" in letter:
        st.download_button("Download response to reviewers", response_docx(letter), f"{project_id}_response_to_reviewers.docx")
    if not records:
        st.info("No revisions yet.")
    for record in records[:40]:
        with st.expander(f"{TITLES[record.section_key]} · {KINDS[record.kind]} · {common.when(record.created_at)}"):
            if record.note:
                st.caption(record.note)
            compare(record, "Original", "Revised")
            decision_buttons(project_id, record, active)
