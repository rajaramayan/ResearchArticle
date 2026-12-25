"""Claude client, academic services, PDFs, analysis, documents, projects and security (areas 1, 7, 9, 10 and 20)."""
import io
import json
from types import SimpleNamespace

import anthropic
import docx
import httpx
import numpy as np
import pandas as pd
import pymupdf
import pytest
from pydantic import BaseModel
from sklearn.metrics import accuracy_score

from tests.conftest import all_rows, dataset_csv, record
from database.models import ApiUsage, ExecutionEvent, ExperimentResult, ManuscriptSection, Paper, Project, ResearchNote
from database.schema import session_scope
from services import (
    academic as http, analysis_service, arxiv_service, crossref_service, database_service as db, document_service, literature_search, openalex_service,
    pdf_service, pubmed_service, security, semantic_scholar_service,
)
from services.anthropic_service import AnthropicService
from services.citations import Citations
from services.errors import BudgetExceeded, ConfigurationError, InvalidModelOutput, ModelRefusal, ServiceUnavailable
from services.manuscript import preservation_problems, stray_citations, unsupported_numbers


class Answer(BaseModel):
    value: int


class FakeClient:
    def __init__(self, text='{"value": 3}', stop="end_turn", error=None):
        self.requests, self.text, self.stop, self.error = [], text, stop, error
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **request):
        if self.error:
            raise self.error
        self.requests.append(request)
        message = SimpleNamespace(model="claude-opus-5-6", stop_reason=self.stop, stop_details=None, content=[SimpleNamespace(type="text", text=self.text)],
                                  usage=SimpleNamespace(input_tokens=1000, output_tokens=500, cache_creation_input_tokens=0, cache_read_input_tokens=None))

        class Stream:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def get_final_message(self): return message

        return Stream()


def ask(client, project, prompt="Question", **k):
    return AnthropicService(client).structured(project_id=project, agent="Test", system="S", prompt=prompt, schema=Answer, **k)


def test_claude_request_usage_and_cache(project):
    client = FakeClient()
    assert ask(client, project).value == 3 and ask(client, project).value == 3
    assert len(client.requests) == 1  # the second answer came from the cache
    assert client.requests[0]["model"] == "claude-opus-5-6" and client.requests[0]["output_config"]["format"]["type"] == "json_schema"
    usage, = all_rows(ApiUsage)
    assert usage.cost_usd == pytest.approx(1000 * 4e-6 + 500 * 20e-6)
    ask(client, project, use_cache=False)
    other = db.create_project(title="Other", topic="Other")
    ask(client, other)  # another project never sees cached answers
    assert len(client.requests) == 3


@pytest.mark.parametrize("client, error", [
    (FakeClient(stop="refusal"), ModelRefusal), (FakeClient(stop="max_tokens"), InvalidModelOutput), (FakeClient(text="{"), InvalidModelOutput),
    (FakeClient(error=anthropic.APIConnectionError(request=None)), ServiceUnavailable)])
def test_claude_errors(project, client, error):
    with pytest.raises(error):
        ask(client, project)


def test_budget_warning_once_and_limit(project):
    db.update_project(project, budget_warning_usd=0.01, budget_limit_usd=0.02)
    for i in range(2):
        ask(FakeClient(), project, prompt=str(i))
    with pytest.raises(BudgetExceeded):
        ask(FakeClient(), project, prompt="last")
    assert len(all_rows(ExecutionEvent, event_type="BUDGET_WARNING")) == 1


def respond(monkeypatch, *contents):
    queue = list(contents)
    monkeypatch.setattr(http, "_wait_turn", lambda host: None)
    monkeypatch.setattr(httpx, "get", lambda url, **k: httpx.Response(200, content=c if isinstance(c := queue.pop(0), bytes) else json.dumps(c).encode(),
                                                                     request=httpx.Request("GET", url)))


def test_crossref_parsing(monkeypatch):
    respond(monkeypatch, {"message": {"items": [{"title": ["A <i>study</i>"], "author": [{"family": "Lee", "given": "Ann"}], "issued": {"date-parts": [[2020, 1]]},
                                                 "container-title": ["Nature"], "DOI": "10.1/ABC", "page": "1-9"}]}})
    assert crossref_service.search("x")[0].pages == "1-9"
    respond(monkeypatch, {"message": {"title": ["A <i>study</i>"], "author": [{"family": "Lee", "given": "Ann"}], "issued": {"date-parts": [[2020]]}, "DOI": "10.1234/ABC"}})
    found = crossref_service.lookup_doi("10.1234/abc")
    assert (found.title, found.authors, found.year, found.doi) == ("A study", ["Lee, Ann"], 2020, "10.1234/abc")


def test_openalex_and_semantic_scholar_parsing(monkeypatch):
    respond(monkeypatch, {"results": [{"title": "T", "authorships": [{"author": {"display_name": "Ada B. Lovelace"}}], "publication_year": 2021, "doi": "https://doi.org/10.1234/X",
                                       "abstract_inverted_index": {"world": [1], "Hello": [0]}, "primary_location": None}]},
            {"data": [{"title": "S", "authors": [{"name": "Al Turing"}], "year": 1950, "externalIds": {"ArXiv": "2001.00001"}}]})
    a, = openalex_service.search("q")
    b, = semantic_scholar_service.search("q")
    assert (a.abstract, a.authors, a.doi) == ("Hello world", ["Lovelace, Ada B."], "10.1234/x") and b.doi == "10.48550/arxiv.2001.00001"


def test_pubmed_and_arxiv_parsing():
    paper, = pubmed_service.parse(b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>7</PMID><Article><Journal><Title>Lancet</Title><JournalIssue><Volume>3</Volume>
        <PubDate><Year>2019</Year></PubDate></JournalIssue></Journal><ArticleTitle>Skin <i>cancer</i>.</ArticleTitle><Abstract><AbstractText>Text.</AbstractText></Abstract>
        <AuthorList><Author><LastName>Roy</LastName><ForeName>B</ForeName></Author></AuthorList></Article></MedlineCitation><PubmedData><ArticleIdList>
        <ArticleId IdType="doi">10.1234/p</ArticleId></ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>""")
    assert (paper.title, paper.authors, paper.year, paper.doi) == ("Skin cancer", ["Roy, B"], 2019, "10.1234/p")
    entry, = arxiv_service.parse(b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2001.07685v2</id><title>FixMatch</title>
        <published>2020-01-21T00:00:00Z</published><summary>S</summary><author><name>Kihyuk Sohn</name></author></entry></feed>""")
    assert (entry.doi, entry.authors, entry.year) == ("10.48550/arxiv.2001.07685", ["Sohn, Kihyuk"], 2020)
    assert arxiv_service.download_pdf("https://evil.example/arxiv.org/x.pdf") is None


def test_search_survives_one_failing_source_and_merges(monkeypatch):
    def down(q, n):
        raise ServiceUnavailable("down")

    preprint = record(1, doi="10.48550/arxiv.1", journal="arXiv:1", pdf_url="https://arxiv.org/pdf/1", source="arXiv")
    monkeypatch.setattr(literature_search, "SOURCES", {"A": lambda q, n: [preprint], "B": lambda q, n: [record(1), record(2)], "C": down})
    found, status = literature_search.search_all(["q"])
    assert len(found) == 2 and found[0].doi == "10.1234/test.1" and found[0].pdf_url and status["C"].startswith("error")
    monkeypatch.setattr(literature_search, "SOURCES", {"C": down})
    with pytest.raises(ServiceUnavailable):
        literature_search.search_all(["q"])


def make_pdf(text="Deep learning for skin lesions. " * 20, doi=""):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((50, 60), "A Paper About Lesions", fontsize=20)
    page.insert_textbox((50, 90, 550, 700), f"{doi}\n{text}", fontsize=10)
    return document.tobytes()


def test_pdf_import_and_retrieval_stay_inside_project(project, monkeypatch):
    monkeypatch.setattr(crossref_service, "lookup_doi", lambda doi: record(1, title="A Paper About Lesions", doi=doi))
    other = db.create_project(title="Other", topic="Other")
    with session_scope() as session:
        paper, note = pdf_service.import_pdf(session, project, "a.pdf", make_pdf(doi="doi: 10.1234/test.9"))
        assert paper.source_status == "verified" and paper.doi == "10.1234/test.9" and "confirmed" in note
        session.flush()
        assert pdf_service.retrieve(session, project, "skin lesions") and not pdf_service.retrieve(session, other, "skin lesions")
        unknown, _ = pdf_service.import_pdf(session, other, "b.pdf", make_pdf())
        assert unknown.title == "A Paper About Lesions" and unknown.authors == [] and unknown.source_status == "incomplete"


@pytest.mark.parametrize("name, data", [("a.pdf", b"not a pdf"), ("a.exe", b"MZ"), ("a.csv", b""), ("a.xlsx", b"zip?"), ("a.csv", b"a\x00b")])
def test_unsafe_uploads_are_rejected(name, data):
    with pytest.raises(ValueError):
        security.validate_upload(name, data, {".pdf", ".csv", ".xlsx"})


def test_analysis_matches_direct_calculation():
    frame = analysis_service.load_table("d.csv", dataset_csv())
    info = analysis_service.profile(frame)
    assert (info["rows"], info["duplicates"], info["missing_cells"]) == (121, 1, 1)
    output = analysis_service.run_models(frame, "label", "classification", ["id"], ["Logistic regression"])
    performance = next(t for t in output.tables if "performance" in t.title)
    matrix = next(t for t in output.tables if "Confusion" in t.title)
    counts = np.array([r[1:] for r in matrix.rows])
    accuracy = next(r for r in performance.rows if r[0] == "Logistic regression")[performance.columns.index("Accuracy")]
    assert accuracy == pytest.approx(counts.trace() / counts.sum(), abs=1e-4)
    assert performance.rows[0][0] == "Majority-class baseline" and accuracy_score([1], [1]) == 1


def test_regression_and_bad_targets():
    x = np.linspace(0, 10, 60)
    frame = pd.DataFrame({"x": x, "y": 3 * x + 1, "text": [f"t{i}" for i in range(60)]})
    output = analysis_service.run_models(frame, "y", "regression", models=["Ridge regression"])
    table = next(t for t in output.tables if "performance" in t.title)
    assert table.rows[1][-1] > 0.95 and any("text" in n for n in output.notes)
    with pytest.raises(ValueError):
        analysis_service.run_models(frame, "text", "regression")
    with pytest.raises(ValueError):
        analysis_service.run_models(frame.head(10), "y", "regression")


def paper(n, **k):
    return SimpleNamespace(**(record(n).__dict__ | k))


@pytest.mark.parametrize("style, in_text, entry", [
    ("APA", "(Author1 & Smith, 2016)", "Author1, A. B., & Smith, C. (2016). Study number 1 of image classification with few labels. *Journal of Tests*, *4*(2), 10–20. https://doi.org/10.1234/test.1"),
    ("Harvard", "(Author1 and Smith 2016)", "Author1, A.B. and Smith, C. (2016) 'Study number 1 of image classification with few labels', *Journal of Tests*, 4(2), pp. 10–20. Available at: https://doi.org/10.1234/test.1."),
    ("IEEE", "[1]", '[1] A. B. Author1 and C. Smith, "Study number 1 of image classification with few labels," *Journal of Tests*, vol. 4, no. 2, pp. 10–20, 2016, doi: 10.1234/test.1.'),
    ("Springer", "[1]", "1. Author1 AB, Smith C (2016) Study number 1 of image classification with few labels. Journal of Tests 4(2):10–20. https://doi.org/10.1234/test.1"),
])
def test_citation_styles(style, in_text, entry):
    c = Citations(style, "See [@P1].", {1: paper(1)})
    assert c.in_text("See [@P1].") == f"See {in_text}." and c.reference_list() == [entry]


def test_citation_order_suffixes_and_bibtex():
    papers = {1: paper(1), 2: paper(2), 3: paper(1, title="Zebra", doi="10.1/z")}
    numbered = Citations("IEEE", "[@P2] [@P1; @P2]", papers)
    assert numbered.in_text("[@P1; @P2]") == "[1], [2]" and numbered.reference_list()[0].startswith("[1] A. B. Author2")
    named = Citations("APA", "[@P1; @P3]", papers)
    assert "2016a" in named.in_text("[@P1]") and "2016b" in named.in_text("[@P3]")
    assert named.bibtex().count("@article") == 2
    assert Citations("APA", "", papers).in_text("[@P9]") == "[UNRESOLVED CITATION]"


def test_number_and_preservation_checks():
    evidence = ["Accuracy 0.9134, 40 patients"]
    assert unsupported_numbers("Accuracy was 91.3% (0.91) in 2020 for 77 people.", evidence) == []
    assert unsupported_numbers("Accuracy was 95.2%.", evidence) == ["95.2%"]
    assert stray_citations("As shown by Lee et al. (2020) and [3]") and not stray_citations("Fine [@P3; @P4]")
    assert preservation_problems("5 mice [@P1] $a+b$", "Five mice [@P1] $a+c$") and not preservation_problems("Rose by 5 [@P1].", "It rose by 5 [@P1].")


def fill_manuscript(project):
    texts = {"title": "Lesions & <Models>", "abstract": "Short abstract.", "introduction": "Intro **bold** with $\\alpha_1 \\le 0.5$ [@P1; @P2].\n\n### Aim\n- one\n- two",
             "methodology": "We use:\n\n$$F_1 = \\frac{2PR}{P + R}$$\n\n| A | B |\n|---|---|\n| 1 | 2 |", "results": "See the table.", "conclusion": "Done."}
    with session_scope() as session:
        session.add(ExperimentResult(project_id=project, kind="table", title="Scores", content={"columns": ["Model", "F1"], "rows": [["RF", 0.91], ["LR", None]]}))
        for i, (key, text) in enumerate(texts.items()):
            session.add(ManuscriptSection(project_id=project, key=key, title=key, position=i, content=text))


@pytest.mark.parametrize("style", ["APA", "IEEE", "Springer", "Harvard"])
def test_documents_in_every_style(stored_papers, style):
    fill_manuscript(stored_papers)
    layout = document_service.templates()[style]
    with session_scope() as session:
        files = document_service.export(session, stored_papers, layout=layout)
        word, pdf = docx.Document(io.BytesIO(files["docx"].data)), pymupdf.open(stream=files["pdf"].data)
        text = "\n".join(p.text for p in word.paragraphs)
        assert "Lesions & <Models>" in text and "@P" not in text and "Table 1. Scores" in text
        assert word.tables[-1].cell(1, 1).text == "0.91" and "m:oMath" in word.element.xml
        assert 'w:instrText' in word.sections[0].footer._element.xml
        content = " ".join(page.get_text() for page in pdf)
        assert "0.91" in content and "References" in content and "@P" not in content
        assert files["bib"].data.count(b"@article") == 2 and b"## " in files["md"].data


def test_project_management_and_isolation(stored_papers):
    with session_scope() as session:
        session.add(ResearchNote(project_id=stored_papers, text="note"))
    copy = db.duplicate_project(stored_papers)
    assert copy != stored_papers and len(all_rows(Paper, project_id=copy)) == 5
    with pytest.raises(ValueError):
        db.delete_project(copy, "wrong")
    db.delete_project(copy, copy)
    assert not all_rows(Paper, project_id=copy) and len(all_rows(Paper)) == 5
    db.set_archived(stored_papers, True)
    assert all_rows(Project)[0].archived
    with pytest.raises(ValueError):
        db.create_project(title=" ", topic="x")


def test_download_links_encryption_and_redaction(monkeypatch):
    token = security.sign_download(5)
    assert security.verify_download(token) == 5
    assert security.verify_download(token.replace("5.", "6.", 1)) is None and security.verify_download(security.sign_download(5, -1)) is None
    assert security.verify_download("a.b.é") is None
    stored = security.encrypt("bot-secret")
    assert "bot-secret" not in stored and security.decrypt(stored) == "bot-secret"
    text = security.redact("https://api.telegram.org/bot123456:ABC-def_ghi/sendMessage sk-ant-api03-xyz password=hunter2 postgres://u:pw1234@host")
    assert not any(s in text for s in ("ABC-def", "xyz", "hunter2", "pw1234"))
    import config

    monkeypatch.setenv("APP_SECRET_KEY", "another-secret-key-000")
    config.get_settings.cache_clear()
    with pytest.raises(ConfigurationError):
        security.decrypt(stored)


def test_migrations_match_models(tmp_path, monkeypatch):
    import config
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext
    from database import schema
    from database.models import Base

    schema.reset_engine_cache()
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'migrated.db').as_posix()}")
    config.get_settings.cache_clear()
    schema.upgrade_database()
    schema.upgrade_database()  # running again is harmless
    with schema.get_engine().connect() as connection:
        assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []


@pytest.mark.parametrize("raw, expected", [
    ("https://doi.org/10.1061/(ASCE)0887-3801(1995)9:4(279)", "10.1061/(asce)0887-3801(1995)9:4(279)"),
    ("10.1016/S0893-6080(05)80023-1", "10.1016/s0893-6080(05)80023-1"), ("10.1234/abc).", "10.1234/abc"), ("not a doi", None)])
def test_doi_brackets(raw, expected):
    from services.academic import clean_doi

    assert clean_doi(raw) == expected


def test_accented_symbols_become_word_equations():
    from services.document_service import _omml

    assert _omml(r"t = \frac{\bar{d}}{\sqrt{s_d^2}}") is not None
