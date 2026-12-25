"""Page 4: Research gaps, objectives, questions and hypotheses."""
import streamlit as st

from agents.research_planner import save_objectives
from database.models import Paper, ResearchGap, ResearchObjective, ResearchPlan
from database.schema import session_scope
from views import common
from services.database_service import latest, rows


def render() -> None:
    st.title("Research Gaps and Objectives")
    project_id = common.current_project()
    common.approval_panel(project_id, "problem", "objectives", "gaps")
    active = common.is_active(project_id)
    with session_scope() as session:
        plan = latest(session, ResearchPlan, project_id)
        items = rows(session, ResearchObjective, project_id, order=ResearchObjective.position)
        gaps = rows(session, ResearchGap, project_id)
        papers = {p.number: p for p in rows(session, Paper, project_id)}
    if not plan:
        st.info("The planning agent has not run yet.")
        return
    left, right = st.tabs(["Plan and objectives", f"Research gaps ({len(gaps)})"])
    with left:
        with st.form("plan"):
            problem = st.text_area("Research problem", plan.problem, height=140)
            significance = st.text_area("Significance", plan.significance, height=110)
            text = lambda kind: "\n".join(i.text for i in items if i.kind == kind)  # noqa: E731
            objectives = st.text_area("Objectives, one per line", text("objective"), height=130)
            questions = st.text_area("Research questions, one per line", text("question"), height=130)
            hypotheses = st.text_area("Hypotheses, one per line", text("hypothesis"), height=100)
            contributions = st.text_area("Expected contributions, one per line", "\n".join(plan.contributions), height=100)
            if st.form_submit_button("Save", disabled=active, type="primary"):
                if not problem.strip() or not common.lines(objectives):
                    st.error("Keep a research problem and at least one objective.")
                else:
                    with session_scope() as session:
                        row = session.get(ResearchPlan, plan.id)
                        row.problem, row.significance, row.contributions = problem.strip(), significance.strip(), common.lines(contributions)
                        save_objectives(session, project_id, common.lines(objectives), common.lines(questions), common.lines(hypotheses))
                    common.done("Plan saved.")
        with st.expander("Research proposal"):
            for part in plan.proposal:
                st.markdown(f"#### {part['heading']}\n{common.readable(part['content'])}")
    with right:
        if not gaps:
            st.info("The gap agent has not run yet.")
        for gap in gaps:
            with st.container(border=True):
                st.markdown(f"**{gap.kind.capitalize()} gap** &nbsp; {common.badge(gap.status)}")
                st.write(common.readable(gap.description))
                st.markdown(f"**Why it matters:** {gap.significance}\n\n**Proposed contribution:** {gap.contribution}\n\n**Evidence:** {common.readable(gap.evidence)}")
                for number in gap.paper_numbers:
                    if number in papers:
                        p = papers[number]
                        st.markdown(f"- P{number}: [{p.title}]({f'https://doi.org/{p.doi}' if p.doi else p.url})")
                with st.expander("Edit"), st.form(f"gap{gap.id}"):
                    description = st.text_area("Description", gap.description)
                    contribution = st.text_area("Proposed contribution", gap.contribution)
                    remove = st.checkbox("Remove this gap")
                    if st.form_submit_button("Save", disabled=active):
                        with session_scope() as session:
                            row = session.get(ResearchGap, gap.id)
                            if remove:
                                session.delete(row)
                            else:
                                row.description, row.contribution = description, contribution
                        common.done("Gap saved.")
