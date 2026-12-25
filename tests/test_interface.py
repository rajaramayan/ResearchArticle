"""Every page renders, empty and with a finished project, and the main actions work."""
import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import all_rows, run_worker, status_of
from database.models import ApprovalRequest, ExperimentResult, Project
from database.schema import session_scope
from orchestration import approval_manager

PAGES = ["dashboard", "project", "monitoring", "literature", "research_gap", "methodology", "analysis", "manuscript", "review", "revision", "humanization",
         "export", "notifications"]


def page(name, project_id=None):
    app = AppTest.from_string(f"from views import {name}\n{name}.render()", default_timeout=60)
    if project_id:
        app.session_state["project_id"] = project_id
    return app.run()


@pytest.fixture
def finished(with_dataset, llm, academic):
    with session_scope() as session:
        session.get(Project, with_dataset).require_final_approval = True
    approval_manager.start_run(with_dataset)
    run_worker(llm)
    return with_dataset


def test_pages_without_projects():
    for name in PAGES:
        assert not page(name).exception, name


def test_pages_with_content(finished):
    for name in PAGES:
        app = page(name, finished)
        assert not app.exception, (name, app.exception)
        assert not app.error, (name, [e.value for e in app.error])


def test_approve_from_the_dashboard(finished, llm):
    app = page("dashboard", finished)
    next(b for b in app.button if b.label == "Approve").click().run()
    assert all_rows(ApprovalRequest)[-1].status == "approved" and status_of(finished) == "queued"
    run_worker(llm)
    assert status_of(finished) == "completed"


def test_create_and_start_project():
    app = page("project")
    app.text_input[0].input("My study")
    app.text_area[0].input("Effects of sleep on memory")
    next(b for b in app.button if b.label == "Create project").click().run()
    project, = all_rows(Project)
    assert (project.title, project.mode) == ("My study", "guided")
    app = page("project", project.id)
    next(b for b in app.button if b.label == "Start research").click().run()
    assert status_of(project.id) == "queued"


def test_whole_app_password_and_download_link(finished, monkeypatch):
    import config
    from streamlit import config as streamlit_config

    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert "APP_PASSWORD" in app.error[0].value and not app.metric  # open to the network without a password
    before = streamlit_config.get_option("server.address")
    streamlit_config.set_option("server.address", "localhost")
    try:
        app = AppTest.from_file("../app.py", default_timeout=60).run()
        assert not app.exception and app.title[0].value == "Dashboard"
    finally:
        streamlit_config.set_option("server.address", before)
    monkeypatch.setenv("APP_PASSWORD", "open sesame")
    config.get_settings.cache_clear()
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert app.title[0].value == "ResearchAgent AI" and not app.metric
    app.text_input[0].input("open sesame")
    app.button[0].click().run()
    assert app.title[0].value == "Dashboard"
    app = AppTest.from_file("../app.py", default_timeout=60)
    app.query_params["download"] = "1.2.bad"
    app.run()
    assert "not valid" in app.error[0].value


def test_no_folder_named_pages():
    """Streamlit would run its files directly on the first visit, without app.py and its password check."""
    from pathlib import Path

    assert not (Path(__file__).parent.parent / "pages").exists()


def test_free_analysis_from_the_page(with_dataset, llm):
    app = page("analysis", with_dataset)
    next(b for b in app.button if b.label == "Run without AI (free)").click().run()
    assert not app.exception
    run_worker(llm)
    results = all_rows(ExperimentResult)
    assert any(r.kind == "table" for r in results) and not llm.calls
