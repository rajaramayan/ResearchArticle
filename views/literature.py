"""Page 3: Literature research."""
import streamlit as st

from database.models import LiteratureFinding, LiteratureReview, Paper
from database.schema import session_scope
from views import common
from services.academic import clean_doi
from services.database_service import latest, rows
from services.pdf_service import import_pdf, retrieve


def render() -> None:
    st.title("Literature")
    project_id = common.current_project()
    active = common.is_active(project_id)
    with session_scope() as session:
        papers = rows(session, Paper, project_id, order=Paper.number)
        findings = {f.paper_id: f for f in rows(session, LiteratureFinding, project_id)}
        review = latest(session, LiteratureReview, project_id)
    listing, upload, search, written = st.tabs([f"Papers ({len(papers)})", "Upload PDFs", "Search full texts", "Literature review"])
    with listing:
        paper_list(project_id, papers, findings, active)
    with upload:
        st.caption("Your PDFs are always included as sources. Their details are taken only from a matching DOI record; otherwise you enter them.")
        files = st.file_uploader("PDF papers", type="pdf", accept_multiple_files=True, disabled=active)
        if st.button("Import", disabled=active or not files, type="primary"):
            for file in files:
                with common.show_errors(), st.spinner(f"Reading {file.name}"):
                    with session_scope() as session:
                        paper, note = import_pdf(session, project_id, file.name, file.getvalue())
                    st.success(f"P{paper.number}: {paper.title}. {note}")
    with search:
        query = st.text_input("Find passages in uploaded and downloaded full texts")
        if query:
            with session_scope() as session:
                found = retrieve(session, project_id, query)
            for paper, chunk in found:
                with st.container(border=True):
                    st.markdown(f"**P{paper.number}, page {chunk.page}** · {paper.title}")
                    st.text(chunk.text)
            if not found:
                st.info("No matching passages.")
    with written:
        if review:
            st.markdown(common.readable(review.content))
            for title, items in (("Trends", review.trends), ("Contradictions", review.contradictions)):
                if items:
                    st.markdown(f"**{title}**\n" + "\n".join(f"- {common.readable(i)}" for i in items))
        else:
            st.info("The literature review has not been written yet.")


def paper_list(project_id: str, papers: list, findings: dict, active: bool) -> None:
    if not papers:
        st.info("No papers yet. The literature agent adds them, or you can upload your own.")
        return
    only = st.toggle("Show only selected papers", True)
    shown = sorted((p for p in papers if p.selected or not only), key=lambda p: -(p.relevance or 0))
    st.dataframe([{"No.": f"P{p.number}", "Title": p.title, "Authors": "; ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else ""),
                   "Year": p.year, "Journal": p.journal, "Relevance": p.relevance, "DOI": f"https://doi.org/{p.doi}" if p.doi else None,
                   "Link": p.url or None, "Found in": p.source, "Record": common.STATUS[p.source_status][0]} for p in shown], hide_index=True, width="stretch",
                 column_config={"DOI": st.column_config.LinkColumn(display_text=r"https://doi\.org/(.*)"), "Link": st.column_config.LinkColumn(display_text="Open"),
                                "Relevance": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d", help="Claude's estimate of usefulness for this project"),
                                "Year": st.column_config.NumberColumn(format="%d")})
    if not shown:
        return
    by_number = {p.number: p for p in shown}
    paper = by_number[st.selectbox("Paper details", list(by_number), format_func=lambda n: f"P{n} · {by_number[n].title}")]
    finding = findings.get(paper.id)
    if finding:
        source = "full text" if finding.basis == "full_text" else "abstract"
        st.caption(f"Summary based on the {source}")
        st.write(finding.summary)
        for label, text in (("Methods", finding.methods), ("Findings", finding.findings), ("Limitations", finding.limitations)):
            st.markdown(f"**{label}:** {text}")
    if paper.abstract:
        with st.expander("Abstract"):
            st.text(paper.abstract)
    with st.expander("Edit details"), st.form(f"paper{paper.id}"), common.show_errors():
        selected = st.checkbox("Use this paper as a source", paper.selected)
        title = st.text_input("Title", paper.title)
        authors = st.text_area("Authors, one per line, as Family, Given", "\n".join(paper.authors))
        left, right = st.columns(2)
        year = left.number_input("Year", 1500, 2100, paper.year, placeholder="Unknown")
        doi = right.text_input("DOI", paper.doi or "")
        journal = st.text_input("Journal", paper.journal)
        if st.form_submit_button("Save", disabled=active):
            if doi and not clean_doi(doi):
                raise ValueError("That DOI is not valid. It should look like 10.1000/xyz.")
            with session_scope() as session:
                row = session.get(Paper, paper.id)
                people = common.lines(authors)
                changed = (row.title, row.authors, row.year, row.doi, row.journal) != (title, people, year, clean_doi(doi), journal)
                row.selected, row.title, row.authors, row.year, row.doi, row.journal = selected, title, people, year, clean_doi(doi), journal
                if changed:  # hand-edited details must be checked again
                    row.source_status = "unverified" if title and people and year else "incomplete"
                    from database.models import Reference

                    for reference in rows(session, Reference, project_id, Reference.paper_id == paper.id):
                        reference.status, reference.checked_at, reference.issues = "unverified", None, ["Edited by the researcher and not checked again"]
            common.done("Paper saved.")


