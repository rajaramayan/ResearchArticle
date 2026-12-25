"""Accepting or undoing one recorded change."""
from __future__ import annotations

from database.models import ManuscriptSection, RevisionRecord
from database.schema import session_scope
from services.database_service import rows


def restore(project_id: str, record_id: int, accept: bool) -> None:
    """Accept keeps the text. Reject restores the original, only while the section still holds this version."""
    with session_scope() as session:
        record = session.get(RevisionRecord, record_id)
        if record is None or record.project_id != project_id:
            raise ValueError("This change does not exist in the project.")
        if not accept:
            section = rows(session, ManuscriptSection, project_id, ManuscriptSection.key == record.section_key)[0]
            if section.content != record.revised:
                raise ValueError("The section has changed since then. Undo the newer change first, or edit the text.")
            if section.approved:
                raise ValueError("The section is approved. Remove the approval first.")
            section.content = record.original
        record.status = "accepted" if accept else "rejected"
