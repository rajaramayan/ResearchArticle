"""Every test gets its own database. Real services, keys and .env files are never used."""
import re
import shutil
import sqlite3

import httpx
import pytest
from sqlalchemy import event

import config
from services.academic import Record

SECRET = "test-secret-key-0123456789"


@pytest.fixture(scope="session")
def empty_database(tmp_path_factory):
    """Built once with the real migrations, then copied for each test."""
    from database import schema

    path = tmp_path_factory.mktemp("template") / "empty.db"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATABASE_URL", f"sqlite:///{path.as_posix()}")
        config.get_settings.cache_clear()
        schema.reset_engine_cache()
        schema.upgrade_database()
        schema.reset_engine_cache()
        config.get_settings.cache_clear()
    return path


@pytest.fixture(autouse=True)
def environment(tmp_path, monkeypatch, empty_database):
    from database import schema
    from orchestration import checkpoints

    for name in config.Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setitem(config.Settings.model_config, "env_file", None)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setenv("CHECKPOINT_PATH", str(tmp_path / "checkpoints.db"))
    monkeypatch.setenv("APP_SECRET_KEY", SECRET)
    monkeypatch.setenv("AGENT_RETRY_BASE_SECONDS", "0")
    monkeypatch.setenv("MIN_RELEVANT_PAPERS", "3")
    config.get_settings.cache_clear()
    schema.reset_engine_cache()
    shutil.copyfile(empty_database, tmp_path / "test.db")
    # Test databases are thrown away, so waiting for the disk after each commit only costs time.
    event.listen(schema.get_engine(), "connect", lambda connection, _: connection.execute("PRAGMA synchronous=OFF"))

    def connect(*args, **kwargs):
        connection = sqlite3.connect(*args, **kwargs)
        connection.execute("PRAGMA synchronous=OFF")
        return connection

    monkeypatch.setattr(checkpoints, "sqlite3", type("sqlite3", (), {"connect": staticmethod(connect)}))

    def blocked(*args, **kwargs):
        raise AssertionError("Tests must not use the network")

    monkeypatch.setattr(httpx, "get", blocked)
    monkeypatch.setattr(httpx, "post", blocked)
    yield
    schema.reset_engine_cache()
    config.get_settings.cache_clear()


def record(n: int, **changes) -> Record:
    values = dict(title=f"Study number {n} of image classification with few labels", authors=[f"Author{n}, Ann B.", "Smith, Carl"], year=2015 + n,
                  journal="Journal of Tests", volume="4", issue="2", pages="10-20", doi=f"10.1234/test.{n}", url=f"https://doi.org/10.1234/test.{n}",
                  abstract=f"We study image classification with few labels. Accuracy reached 91.{n}% on a public dataset.", source="Crossref", pub_type="journal-article")
    return Record(**values | changes)


class FakeLLM:
    """Returns valid structured answers. `answers[SchemaName]` replaces one with a value, an exception or a function."""

    def __init__(self):
        self.calls, self.prompts, self.answers = [], [], {}

    def structured(self, *, project_id, agent, system, prompt, schema, context="", use_cache=True):
        self.calls.append(schema.__name__)
        self.prompts.append((schema.__name__, system, context, prompt))
        custom = self.answers.get(schema.__name__)
        if isinstance(custom, list):
            custom = custom.pop(0) if custom else None
        if isinstance(custom, Exception):
            raise custom
        value = custom(prompt, context) if callable(custom) else custom
        if value is None:
            value = getattr(self, f"_{schema.__name__}")(prompt, context, schema)
        return value if isinstance(value, schema) else schema.model_validate(value)

    def _Plan(self, p, c, s):
        return {"domain": "Machine Learning", "problem": "Image classifiers need many labels, which are costly to obtain.", "significance": "Labels are expensive.",
                "objectives": ["Measure performance with few labels"], "questions": ["How well do models perform with few labels?"],
                "hypotheses": ["Semi-supervised learning performs better"], "contributions": ["A comparison"], "keywords": ["image classification", "few labels"],
                "proposal": [{"heading": "Background", "content": "Text"}]}

    def _Queries(self, p, c, s):
        return {"queries": ["image classification few labels"]}

    def _Assessments(self, p, c, s):
        numbers = re.findall(r'name="P(\d+)"', p)
        return {"papers": [{"number": int(n), "relevance": 80, "theme": "Few labels", "summary": "A study.", "methods": "Deep learning", "findings": "Good results",
                            "limitations": "Small sample"} for n in numbers]}

    def _Review(self, p, c, s):
        text = "Several studies examine learning with few labels and compare their methods in depth. "
        return {"content": "### Few labels\n" + text * 4 + "[@P1; @P2; @P3] More evidence exists [@P4; @P5].", "trends": ["More work each year [@P1]"], "contradictions": []}

    def _Gaps(self, p, c, s):
        return {"gaps": [{"kind": "empirical", "description": "Few studies use small samples.", "evidence": "Stated as a limitation.", "paper_numbers": [1, 2],
                          "significance": "High", "contribution": "Test it"}]}

    def _MethodologyPlan(self, p, c, s):
        return {"research_design": "Controlled comparison", "algorithms": [{"name": "Random forest", "rationale": "Strong baseline"}], "statistical_tests": ["t-test"],
                **{k: ["Item"] for k in ("dataset_requirements", "data_collection", "preprocessing", "experimental_procedure", "evaluation_metrics",
                                         "comparison_experiments", "reproducibility", "ethics")}}

    def _AnalysisChoice(self, p, c, s):
        return {"run_models": True, "target": "label", "task": "classification", "exclude": ["id"], "reason": "It is the outcome"}

    def _Interpretation(self, p, c, s):
        return {"text": "The models performed better than the baseline.", "key_findings": ["Models beat the baseline"]}

    def _Outline(self, p, c, s):
        return {k: "A comparison of classifiers" if k == "title" else {"points": ["Point one"]} for k in s.model_fields}

    def _SectionText(self, p, c, s):
        return {"content": "Earlier studies examined this question in detail [@P1; @P2]. This section explains the next step."}

    def _FrontMatter(self, p, c, s):
        return {"title": "A comparison of classifiers with few labels", "abstract": "This paper compares classifiers trained with few labels.", "keywords": ["labels", "classification"]}

    def _Corrected(self, p, c, s):
        return {"content": "Earlier studies examined this question [@P1]."}

    def _PeerReview(self, p, c, s):
        first = "round 1" in p
        comment = {"severity": "major", "category": "discussion", "section": "discussion", "comment": "The discussion is thin.", "recommendation": "Expand it.", "needs_researcher": False}
        return {"scores": {k: 3 for k in s.model_fields["scores"].annotation.model_fields}, "comments": [comment] if first else [],
                "assessment": "A reasonable paper.", "recommendation": "major revision" if first else "accept"}

    def _Revised(self, p, c, s):
        ids = re.findall(r"^Comment (\d+) \(", p, re.M)
        return {"content": "The findings agree with earlier work [@P1; @P2] and extend it with a broader discussion.",
                "responses": [{"comment_id": int(i), "outcome": "addressed", "response": "Expanded the discussion."} for i in ids]}

    def _Assignments(self, p, c, s):
        return {"assignments": [{"comment_id": int(i), "section": "discussion"} for i in re.findall(r"^Comment (\d+):", p, re.M)]}

    def _Refined(self, p, c, s):
        return {"content": p.split("\n\n", 1)[1].replace("in detail", "closely")}

    def _Consistency(self, p, c, s):
        return {"problems": []}


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def academic(monkeypatch):
    """Five publications available from the search and the DOI registry."""
    from services import arxiv_service, crossref_service, literature_search

    records = {r.doi: r for r in (record(n) for n in range(1, 6))}
    monkeypatch.setattr(literature_search, "SOURCES", {"Crossref": lambda q, n: [record(i) for i in range(1, 6)]})
    monkeypatch.setattr(crossref_service, "lookup_doi", records.get)
    monkeypatch.setattr(crossref_service, "search", lambda q, n=3: [])
    monkeypatch.setattr(arxiv_service, "download_pdf", lambda url: None)
    return records


@pytest.fixture
def project():
    from services.database_service import create_project

    return create_project(title="Few-label classification", topic="Image classification with few labels", mode="autonomous", require_final_approval=False)


@pytest.fixture
def stored_papers(project):
    from database.schema import session_scope
    from services.literature_search import store

    with session_scope() as session:
        for paper in store(session, project, [record(n) for n in range(1, 6)]):
            paper.selected = True
    return project


def dataset_csv(rows: int = 120) -> bytes:
    import numpy as np

    rng = np.random.default_rng(1)
    x = rng.normal(size=(rows, 2))
    lines = ["id,x1,x2,group,label"] + [f"{i},{a:.4f},{'' if i == 3 else f'{b:.4f}'},{'a' if i % 2 else 'b'},{'yes' if a + b > 0 else 'no'}" for i, (a, b) in enumerate(x)]
    return "\n".join([*lines, lines[-1]]).encode()


@pytest.fixture
def with_dataset(project):
    from database.models import Dataset
    from database.schema import session_scope
    from services import analysis_service
    from services.database_service import save_file

    data = dataset_csv()
    with session_scope() as session:
        stored = save_file(session, project, "dataset", "data.csv", "text/csv", data)
        session.add(Dataset(project_id=project, name="data.csv", file_id=stored.id, profile=analysis_service.profile(analysis_service.load_table("data.csv", data))))
    return project


def run_worker(llm, limit=20):
    from workers.agent_worker import Worker

    worker = Worker(llm)
    for _ in range(limit):
        if not worker.run_once():
            return
    raise AssertionError("The queue did not become empty")


def status_of(project_id):
    from database.models import Project
    from database.schema import session_scope

    with session_scope() as session:
        return session.get(Project, project_id).status


def all_rows(model, **filters):
    from database.schema import session_scope

    with session_scope() as session:
        return list(session.query(model).filter_by(**filters))
