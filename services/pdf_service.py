"""PDF text extraction, upload import and project-level retrieval."""
from __future__ import annotations

import re

import pymupdf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from database.models import DocumentChunk, Paper
from services import crossref_service
from services.academic import Record, clean_doi, clean_text, normalize_title
from services.database_service import save_file
from services.errors import ServiceUnavailable
from services.security import validate_upload

CHUNK = 1500
MAX_PAGES = 600


def extract_pages(data: bytes) -> list[str]:
    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.needs_pass:
                raise ValueError("The PDF is password protected.")
            if document.page_count > MAX_PAGES:
                raise ValueError(f"The PDF has more than {MAX_PAGES} pages.")
            return [page.get_text("text").replace("\x00", "") for page in document]
    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
        raise ValueError("The PDF is damaged and cannot be read.") from exc


def guess_title(data: bytes) -> str:
    """The largest text on page one; PDF metadata titles are often wrong."""
    with pymupdf.open(stream=data, filetype="pdf") as document:
        spans = [s for b in document[0].get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"]
                 if s["text"].strip()]
        if not spans:
            return clean_text(document.metadata.get("title"))
        size = max((s["size"] for s in spans if len(s["text"].strip()) > 3), default=0)
        return clean_text(" ".join(s["text"] for s in spans if abs(s["size"] - size) < 0.5))[:400]


def chunk_pages(pages: list[str]) -> list[tuple[int, str]]:
    chunks = []
    for number, page in enumerate(pages, 1):
        current = ""
        for paragraph in re.split(r"\n\s*\n|(?<=[.!?])\n", page):
            paragraph = clean_spaces(paragraph)
            while len(paragraph) > CHUNK:
                chunks.append((number, paragraph[:CHUNK]))
                paragraph = paragraph[CHUNK:]
            if len(current) + len(paragraph) > CHUNK and current:
                chunks.append((number, current))
                current = ""
            current = f"{current} {paragraph}".strip()
        if current:
            chunks.append((number, current))
    return [c for c in chunks if len(c[1]) > 40]


def clean_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def index_paper(session: Session, paper: Paper, pages: list[str]) -> int:
    session.execute(delete(DocumentChunk).where(DocumentChunk.paper_id == paper.id))
    chunks = chunk_pages(pages)
    session.add_all(DocumentChunk(project_id=paper.project_id, paper_id=paper.id, page=page, position=i, text=text)
                    for i, (page, text) in enumerate(chunks))
    return len(chunks)


def import_pdf(session: Session, project_id: str, name: str, data: bytes) -> tuple[Paper, str]:
    """Store an uploaded paper. Bibliographic details come only from a DOI record that matches the text."""
    from services.literature_search import store

    validate_upload(name, data, {".pdf"})
    pages = extract_pages(data)
    front = " ".join(pages[:2])
    if len(clean_text(" ".join(pages))) < 200:
        raise ValueError("No readable text was found. The PDF may be a scan without text recognition.")
    match = re.search(r"10\.\d{4,9}/[^\s\"<>]+", front)
    record, note = None, "No DOI was found, so please check the details."
    if match:
        try:
            found = crossref_service.lookup_doi(clean_doi(match.group()) or "")
            if found and normalize_title(found.title)[:60] in normalize_title(front):
                record, note = found, f"Details confirmed by {found.source}."
            elif found:
                note = "The DOI in the file belongs to a different title, so please check the details."
        except ServiceUnavailable:
            note = "The DOI service could not be reached, so please check the details."
    if record is None:
        record = Record(title=guess_title(data) or name, source="Upload")
    stored = save_file(session, project_id, "paper", name, "application/pdf", data)
    paper = store(session, project_id, [record])[0]
    paper.file_id, paper.selected = stored.id, True
    index_paper(session, paper, pages)
    return paper, note


def retrieve(session: Session, project_id: str, query: str, limit: int = 8,
             paper_id: int | None = None) -> list[tuple[Paper, DocumentChunk]]:
    """Most relevant passages in this project's documents, using TF-IDF vectors."""
    statement = select(Paper, DocumentChunk).join(DocumentChunk, DocumentChunk.paper_id == Paper.id).where(
        DocumentChunk.project_id == project_id, Paper.project_id == project_id)
    if paper_id:
        statement = statement.where(Paper.id == paper_id)
    found = session.execute(statement).all()
    if not found or not query.strip():
        return []
    try:
        matrix = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform([query] + [c.text for _, c in found])
    except ValueError:  # only stop words
        return []
    scores = linear_kernel(matrix[0], matrix[1:])[0]
    return [tuple(found[i]) for i in scores.argsort()[::-1][:limit] if scores[i] > 0]
