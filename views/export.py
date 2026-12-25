"""Page 13: Final manuscript export."""
import json

import streamlit as st
from pydantic import ValidationError

from database.models import IntegrityReport, StoredFile
from database.schema import session_scope
from views import common
from services import document_service as documents
from services.citations import STYLES
from services.database_service import latest, require_project, rows, update_project


def render() -> None:
    st.title("Final Export")
    project_id = common.current_project()
    common.approval_panel(project_id, "final")
    active = common.is_active(project_id)
    with session_scope() as session:
        project = require_project(session, project_id)
        report = latest(session, IntegrityReport, project_id)
        files = rows(session, StoredFile, project_id, StoredFile.category == "export", order=StoredFile.id.desc())
    if project.status != "completed":
        st.warning("This project is not complete. Files created now are drafts and may contain unverified content.")
    elif report and report.issues:
        st.info(f"The integrity check passed with {len(report.issues)} warnings. See the Peer Review page.")
    layout = documents.project_layout(project)
    templates = documents.templates()
    with st.expander("Journal template and layout"):
        name = st.selectbox("Start from template", list(templates), index=None, placeholder="Keep current layout")
        if name and st.button("Apply template", disabled=active):
            update_project(project_id, layout=templates[name].model_dump(), citation_style=name)
            common.done("Template applied.")
        uploaded = st.file_uploader("Custom template (JSON)", type="json", help="Use a downloaded layout as a starting point.")
        if uploaded and st.button("Apply custom template", disabled=active):
            try:
                custom = documents.Layout(**json.loads(uploaded.getvalue()))
                if custom.citation_style not in STYLES:
                    raise ValueError(f"citation_style must be one of {', '.join(STYLES)}")
                update_project(project_id, layout=custom.model_dump(), citation_style=custom.citation_style)
                common.done("Custom template applied.")
            except (ValidationError, ValueError, TypeError) as exc:
                st.error(f"The template is not valid: {exc}")
        st.download_button("Download current layout", json.dumps(layout.model_dump(), indent=2), "layout.json")
        with st.form("layout"):
            a, b, c = st.columns(3)
            pick = lambda column, label, options, value: column.selectbox(label, options, options.index(value))  # noqa: E731
            values = {
                "citation_style": pick(a, "Reference style", list(STYLES), layout.citation_style),
                "paper_size": pick(b, "Paper size", ["A4", "Letter"], layout.paper_size),
                "columns": pick(c, "Columns", [1, 2], layout.columns),
                "font_family": a.text_input("Font", layout.font_family),
                "font_size": b.number_input("Font size", 8.0, 16.0, layout.font_size, 0.5),
                "line_spacing": c.number_input("Line spacing", 1.0, 3.0, layout.line_spacing, 0.25),
                "margin_cm": a.number_input("Margins (cm)", 1.0, 5.0, layout.margin_cm, 0.1),
                "heading_size": b.number_input("Heading size", 8.0, 24.0, layout.heading_size, 0.5),
                "heading_align": pick(c, "Heading alignment", ["left", "center"], layout.heading_align),
                "heading_numbering": pick(a, "Heading numbers", ["none", "decimal", "roman"], layout.heading_numbering),
                "figure_placement": pick(b, "Figures and tables", ["inline", "end"], layout.figure_placement),
                "table_style": pick(c, "Table lines", ["three-line", "grid"], layout.table_style),
                "table_font_size": a.number_input("Table font size", 6.0, 14.0, layout.table_font_size, 0.5),
                "reference_font_size": b.number_input("Reference font size", 7.0, 16.0, layout.reference_font_size, 0.5),
                "reference_hanging_indent": c.checkbox("Hanging indent for references", layout.reference_hanging_indent),
            }
            if st.form_submit_button("Save layout", disabled=active):
                update_project(project_id, layout=documents.Layout(template="Custom", **values).model_dump(), citation_style=values["citation_style"])
                common.done("Layout saved.")
    if st.button("Create files", type="primary", disabled=active):
        with common.show_errors(), st.spinner("Creating files"):
            with session_scope() as session:
                documents.export(session, project_id)
            common.done("The files are ready.")
    st.subheader("Files")
    if not files:
        st.caption("No files yet.")
    for stored in files[:20]:
        left, right = st.columns([5, 1], vertical_alignment="center")
        left.markdown(f"{stored.name}  \n:gray[{common.when(stored.created_at)} · {stored.size / 1024:.0f} KB]")
        with session_scope() as session:
            right.download_button("Download", session.get(StoredFile, stored.id).data, stored.name, stored.mime, key=f"file{stored.id}", width="stretch")
