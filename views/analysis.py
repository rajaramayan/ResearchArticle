"""Page 6: Data analysis."""
import pandas as pd
import plotly.express as px
import streamlit as st

from database.models import Dataset, ExperimentResult, StoredFile
from database.schema import session_scope
from views import common
from services import analysis_service as engine
from services.database_service import rows, save_file
from services.security import safe_filename, validate_upload

FORMATS = ["csv", "tsv", "xlsx"]


@st.cache_data(show_spinner=False, max_entries=5)
def load(file_id: int, name: str, project_id: str) -> pd.DataFrame:
    with session_scope() as session:
        stored = session.get(StoredFile, file_id)
        if stored.project_id != project_id:
            raise ValueError("This dataset belongs to another project.")
        return engine.load_table(name, stored.data)


def render() -> None:
    st.title("Data Analysis")
    project_id = common.current_project()
    common.approval_panel(project_id, "findings")
    active = common.is_active(project_id)
    common.job_status(project_id, "analysis")
    with session_scope() as session:
        datasets = rows(session, Dataset, project_id)
        results = rows(session, ExperimentResult, project_id)
        figures = {f.id: f.data for f in rows(session, StoredFile, project_id, StoredFile.category == "figure")}
    data, output, own = st.tabs([f"Datasets ({len(datasets)})", "Results", "Add your own results"])
    with data:
        with st.form("upload", clear_on_submit=True), common.show_errors():
            file = st.file_uploader("CSV, TSV or Excel dataset", type=FORMATS)
            if st.form_submit_button("Add dataset", disabled=active, type="primary") and file:
                validate_upload(file.name, file.getvalue(), {f".{f}" for f in FORMATS})
                frame = engine.load_table(file.name, file.getvalue())
                with session_scope() as session:
                    stored = save_file(session, project_id, "dataset", file.name, file.type or "text/csv", file.getvalue())
                    session.add(Dataset(project_id=project_id, name=safe_filename(file.name), file_id=stored.id, profile=engine.profile(frame)))
                common.done("Dataset added.")
        for dataset in datasets:
            with common.show_errors():
                show_dataset(project_id, dataset, active)
        if datasets:
            st.caption("Both buttons calculate the statistics, models and charts on this computer and replace the earlier computed results. "
                       "Without AI, choose the target column under Model settings first, and write the explanation yourself.")
            free, paid, _ = st.columns([2, 2, 3])
            if free.button("Run without AI (free)", disabled=active, width="stretch", help="Needs no API key. Models run only for datasets set to \"Use my settings\"."):
                common.submit(project_id, "analysis", {"without_ai": True})
                common.done("The free analysis was queued.")
            if paid.button("Run analysis now", disabled=active, width="stretch", help="Uses your Claude API credit to choose settings and interpret the results."):
                common.submit(project_id, "analysis")
                common.done("The analysis was queued.")
    with output:
        if not results:
            st.info("No results yet.")
        for r in results:
            source = "Computed from your dataset" if r.origin == "computed" else "Provided by you"
            st.markdown(f"**{r.title}**")
            st.caption(source)
            if r.kind == "table":
                frame = pd.DataFrame(r.content["rows"], columns=r.content["columns"])
                st.dataframe(frame.astype(str) if frame.dtypes.eq(object).any() else frame, hide_index=True, width="stretch")
                st.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8-sig"), f"result_{r.id}.csv", key=f"csv{r.id}")
            elif r.kind == "figure" and r.file_id in figures:
                st.image(figures[r.file_id], width=640)
            elif r.kind == "interpretation":
                st.markdown(r.content.get("text", ""))
    with own, st.form("results", clear_on_submit=True), common.show_errors():
        st.caption("Add a result table from work done outside this application. The first row must contain the column names.")
        title = st.text_input("Table title")
        file = st.file_uploader("Result table", type=FORMATS)
        if st.form_submit_button("Add results", disabled=active):
            if not title.strip() or not file:
                raise ValueError("Give the table a title and choose a file.")
            validate_upload(file.name, file.getvalue(), {f".{f}" for f in FORMATS})
            frame = engine.load_table(file.name, file.getvalue())
            if len(frame) > 60 or len(frame.columns) > 12:
                raise ValueError("A result table can have at most 60 rows and 12 columns. Use Datasets for raw data.")
            with session_scope() as session:
                session.add(ExperimentResult(project_id=project_id, kind="table", title=title.strip(), origin="researcher", content={
                    "columns": list(frame.columns), "rows": [[None if pd.isna(v) else v if isinstance(v, (int, float, str)) else str(v) for v in row]
                                                             for row in frame.astype(object).values.tolist()]}))
            common.done("Results added.")


def show_dataset(project_id: str, dataset: Dataset, active: bool) -> None:
    frame, info = load(dataset.file_id, dataset.name, project_id), dataset.profile
    with st.container(border=True):
        st.subheader(dataset.name)
        for column, (label, value) in zip(st.columns(4), (("Rows", info["rows"]), ("Columns", len(info["columns"])), ("Missing cells", info["missing_cells"]),
                                                         ("Duplicate rows", info["duplicates"]))):
            column.metric(label, value)
        preview, stats, chart, models = st.tabs(["Preview", "Statistics", "Chart", "Model settings"])
        preview.dataframe(frame.head(100), width="stretch")
        stats.dataframe([{k: str(v) for k, v in c.items()} for c in info["columns"]], hide_index=True, width="stretch")
        with chart:
            name = st.selectbox("Column", list(frame.columns), key=f"chart{dataset.id}")
            if pd.api.types.is_numeric_dtype(frame[name]):
                figure = px.histogram(frame, x=name, nbins=40, color_discrete_sequence=["#1f6f8b"])
            else:
                counts = frame[name].astype(str).value_counts().head(20)
                figure = px.bar(x=counts.index, y=counts.values, labels={"x": name, "y": "Count"}, color_discrete_sequence=["#1f6f8b"])
            st.plotly_chart(figure, width="stretch", key=f"plot{dataset.id}")
        with models:
            config = dataset.config or {}
            choices = {"auto": "Let the analysis agent decide", "manual": "Use my settings", "off": "Descriptive statistics only"}
            current = "off" if config.get("models") == "off" else "manual" if config.get("target") else "auto"
            mode = st.radio("Predictive models", list(choices), list(choices).index(current), format_func=choices.get, key=f"mode{dataset.id}")
            values = {"models": "off"} if mode == "off" else {}
            if mode == "manual":
                names = list(frame.columns)
                target = st.selectbox("Target column", names, names.index(config["target"]) if config.get("target") in names else len(names) - 1, key=f"target{dataset.id}")
                tasks = ["classification", "regression"]
                task = st.selectbox("Task", tasks, tasks.index(config["task"] if config.get("target") == target else engine.suggested_task(frame, target)), key=f"task{dataset.id}")
                available = engine.CLASSIFIERS if task == "classification" else engine.REGRESSORS
                chosen = st.multiselect("Models", list(available), [m for m in config.get("model_names", []) if m in available] or list(available), key=f"models{dataset.id}{task}")
                exclude = st.multiselect("Exclude columns", [n for n in names if n != target], [c for c in config.get("exclude", []) if c != target], key=f"exclude{dataset.id}",
                                         help="Leave out identifiers and columns that reveal the answer.")
                size = st.slider("Share of rows for testing", 0.1, 0.5, config.get("test_size", 0.2), 0.05, key=f"size{dataset.id}")
                values = {"target": target, "task": task, "model_names": chosen, "exclude": exclude, "test_size": size}
            if st.button("Save model settings", key=f"save{dataset.id}", disabled=active):
                with session_scope() as session:
                    session.get(Dataset, dataset.id).config = values
                common.done("Model settings saved.")
        if st.button("Remove dataset and its results", key=f"remove{dataset.id}", disabled=active):
            with session_scope() as session:
                for r in rows(session, ExperimentResult, project_id, ExperimentResult.dataset_id == dataset.id):
                    if r.file_id:
                        session.delete(session.get(StoredFile, r.file_id))
                    session.delete(r)
                session.delete(session.get(StoredFile, dataset.file_id))
                session.delete(session.get(Dataset, dataset.id))
            common.done("Dataset removed.")
