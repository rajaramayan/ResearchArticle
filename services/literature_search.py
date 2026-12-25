"""Searches every academic database, merges duplicates and stores records."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Paper
from services import arxiv_service, crossref_service, openalex_service, pubmed_service, semantic_scholar_service
from services.academic import Record, normalize_title
from services.database_service import next_paper_number
from services.errors import ServiceUnavailable

log = logging.getLogger(__name__)
SOURCES = {"OpenAlex": openalex_service.search, "Crossref": crossref_service.search,
           "Semantic Scholar": semantic_scholar_service.search, "PubMed": pubmed_service.search,
           "arXiv": arxiv_service.search}


def search_all(queries: list[str], per_source: int = 15) -> tuple[list[Record], dict[str, str]]:
    """Returns merged records and a status line per source. One failing source does not stop the rest."""
    def run(name: str) -> tuple[list[Record], str]:
        found: list[Record] = []
        for query in queries:
            try:
                found += SOURCES[name](query, per_source)
            except ServiceUnavailable as exc:
                return found, f"error after {len(found)} records: {exc}"
            except Exception as exc:  # an unexpected response format from one provider
                log.exception("Search failed for %s", name)
                return found, f"error after {len(found)} records: {type(exc).__name__}"
        return found, f"{len(found)} records"

    with ThreadPoolExecutor(len(SOURCES)) as pool:
        results = dict(zip(SOURCES, pool.map(run, SOURCES)))
    status = {name: result[1] for name, result in results.items()}
    if all(s.startswith("error") for s in status.values()):
        raise ServiceUnavailable("No academic database could be reached: " + "; ".join(status.values()))
    return merge([r for records, _ in results.values() for r in records]), status


def merge(records: list[Record]) -> list[Record]:
    """Combine duplicates by DOI or title, filling empty fields from the other copy."""
    merged: list[Record] = []
    index: dict[str, Record] = {}
    for record in records:
        title_key = "t:" + normalize_title(record.title)
        if len(title_key) < 10:
            continue
        kept = (index.get(f"d:{record.doi}") if record.doi else None) or index.get(title_key)
        if kept is None:
            kept = record
            merged.append(record)
        else:
            preprint = lambda r: "arxiv" in (r.doi or "")  # noqa: E731
            if preprint(kept) and record.doi and not preprint(record):
                # Prefer the published version's details as one consistent set.
                for name in ("doi", "journal", "volume", "issue", "pages", "publisher", "year", "url", "pub_type", "source"):
                    setattr(kept, name, getattr(record, name))
            elif record.doi == kept.doi or not record.doi or not kept.doi:
                for item in fields(Record):
                    if not getattr(kept, item.name):
                        setattr(kept, item.name, getattr(record, item.name))
            if not kept.abstract:
                kept.abstract = record.abstract
            if not kept.pdf_url:
                kept.pdf_url = record.pdf_url
        index[title_key] = kept
        if record.doi:
            index[f"d:{record.doi}"] = kept
    return merged


def prefilter(records: list[Record], topic: str, limit: int) -> list[Record]:
    """Keep the records most similar to the topic before spending tokens on them."""
    records = [r for r in records if r.abstract and r.authors and r.year]
    if len(records) <= limit:
        return records
    matrix = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(
        [topic] + [f"{r.title} {r.title} {r.abstract}" for r in records])
    scores = linear_kernel(matrix[0], matrix[1:])[0]
    return [records[i] for i in scores.argsort()[::-1][:limit]]


def store(session: Session, project_id: str, records: list[Record]) -> list[Paper]:
    """Save records, reusing papers the project already has."""
    known = {p.identity_key: p for p in session.scalars(select(Paper).where(Paper.project_id == project_id))}
    titles = {normalize_title(p.title): p for p in known.values()}
    number = next_paper_number(session, project_id)
    stored = []
    for record in records:
        paper = known.get(record.identity[:400]) or titles.get(normalize_title(record.title))
        if paper is None:
            values = {f.name: getattr(record, f.name) for f in fields(Record)}
            paper = Paper(project_id=project_id, number=number, identity_key=record.identity[:400],
                          source_status=record.source_status, **values)
            session.add(paper)
            known[paper.identity_key] = titles[normalize_title(record.title)] = paper
            number += 1
        stored.append(paper)
    session.flush()
    return stored
