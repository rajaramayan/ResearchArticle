"""Page 8: Academic peer review."""
import streamlit as st

from database.models import IntegrityReport, Paper, Reference, ReviewerComment, ReviewSummary
from database.schema import session_scope
from views import common
from services.database_service import latest, rows
from services.manuscript import SECTIONS, TITLES


def render() -> None:
    st.title("Academic Peer Review")
    project_id = common.current_project()
    common.approval_panel(project_id, "integrity")
    active = common.is_active(project_id)
    with session_scope() as session:
        summaries = rows(session, ReviewSummary, project_id, order=ReviewSummary.round.desc())
        comments = rows(session, ReviewerComment, project_id)
        references = rows(session, Reference, project_id, Reference.cited.is_(True))
        papers = {p.id: p for p in rows(session, Paper, project_id)}
        report = latest(session, IntegrityReport, project_id)
    review, check, integrity = st.tabs(["Reviews", f"References ({len(references)})", "Integrity check"])
    with review:
        if not summaries:
            st.info("The review agent has not run yet.")
        for summary in summaries:
            with st.expander(f"Round {summary.round}: {summary.recommendation}", expanded=summary is summaries[0]):
                st.write(summary.assessment)
                st.dataframe([{"Criterion": k.replace("_", " ").capitalize(), "Score out of 5": v} for k, v in summary.scores.items()], hide_index=True)
                for c in (c for c in comments if c.round == summary.round):
                    with st.container(border=True):
                        who = {"reviewer": "", "integrity": " · from the integrity check", "researcher": " · from you"}[c.source]
                        st.markdown(f"**{c.severity.capitalize()}** · {TITLES.get(c.section_key, 'General')}{who} &nbsp; {common.badge(c.status)}")
                        st.write(c.comment)
                        if c.recommendation:
                            st.markdown(f"**Recommended:** {c.recommendation}")
                        if c.response:
                            st.markdown(f"**Response:** {c.response}")
        if summaries:
            with st.form("comment", clear_on_submit=True):
                st.markdown("**Add your own comment for the revision agent**")
                section = st.selectbox("Section", [k for k, _ in SECTIONS], format_func=TITLES.get)
                text = st.text_area("Comment")
                if st.form_submit_button("Add comment", disabled=active) and text.strip():
                    with session_scope() as session:
                        session.add(ReviewerComment(project_id=project_id, round=summaries[0].round, source="researcher", severity="major", section_key=section, comment=text.strip()))
                    common.done("Comment added. It is used the next time the revision stage runs.")
    with check:
        st.caption("Verified means the details matched the registry named in the table.")
        st.dataframe([{"No.": f"P{papers[r.paper_id].number}", "Title": papers[r.paper_id].title, "Status": common.STATUS[r.status][0], "Checked against": r.checked_against,
                       "Notes": "; ".join(r.issues), "Checked": common.when(r.checked_at)} for r in references], hide_index=True, width="stretch")
    with integrity:
        if not report:
            st.info("The integrity check has not run yet.")
            return
        (st.success if report.passed else st.error)("Passed" if report.passed else "Not passed")
        st.caption("Checks: " + "; ".join(report.checks))
        for issue in report.issues:
            show = st.error if issue["severity"] == "blocking" else st.warning
            show(f"{TITLES.get(issue['section'], 'General')}: {common.readable(issue['problem'])}" + (f"\n\n{issue['correction']}" if issue["correction"] else ""))
