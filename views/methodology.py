"""Page 5: Research methodology."""
import streamlit as st

from agents.methodology_expert import MethodologyPlan
from database.models import Methodology
from database.schema import session_scope
from views import common
from services.database_service import latest

TITLES = {"research_design": "Research design", "dataset_requirements": "Dataset requirements", "data_collection": "Data collection", "preprocessing": "Preprocessing",
          "algorithms": "Algorithms and techniques", "experimental_procedure": "Experimental design", "evaluation_metrics": "Evaluation metrics",
          "statistical_tests": "Statistical procedures", "comparison_experiments": "Comparison experiments", "reproducibility": "Reproducibility", "ethics": "Ethics"}


def render() -> None:
    st.title("Research Methodology")
    project_id = common.current_project()
    common.approval_panel(project_id, "methodology")
    active = common.is_active(project_id)
    with session_scope() as session:
        record = latest(session, Methodology, project_id)
    if not record:
        st.info("The methodology agent has not run yet.")
        return
    st.caption("This is a proposal. It does not mean that any experiment has been carried out.")
    view, edit = st.tabs(["Methodology", "Edit"])
    with view:
        for key, title in TITLES.items():
            value = record.content.get(key)
            if value:
                st.subheader(title)
                st.markdown(value if isinstance(value, str) else "\n".join(f"- **{v['name']}:** {v['rationale']}" if isinstance(v, dict) else f"- {v}" for v in value))
    with edit, st.form("methodology"):
        st.caption("One item per line. Write techniques as Name: reason.")
        values = {}
        for key, title in TITLES.items():
            value = record.content.get(key, "")
            text = value if isinstance(value, str) else "\n".join(f"{v['name']}: {v['rationale']}" if isinstance(v, dict) else v for v in value)
            values[key] = st.text_area(title, text)
        if st.form_submit_button("Save", disabled=active, type="primary"):
            content = {k: v.strip() if k == "research_design" else common.lines(v) for k, v in values.items()}
            content["algorithms"] = [dict(zip(("name", "rationale"), (s.strip() for s in f"{a}:".split(":", 1)))) for a in content["algorithms"]]
            for a in content["algorithms"]:
                a["rationale"] = a["rationale"].rstrip(":")
            with common.show_errors(), session_scope() as session:
                session.add(Methodology(project_id=project_id, content=MethodologyPlan(**content).model_dump()))
            common.done("Methodology saved.")
