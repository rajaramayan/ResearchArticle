"""arXiv search and PDF download."""
from __future__ import annotations

import re
from urllib.parse import urlparse

import feedparser

from config import get_settings
from services.academic import Record, clean_doi, clean_text, flip_name, get
from services.errors import ServiceUnavailable


def search(query: str, limit: int = 20) -> list[Record]:
    words = [w for w in re.findall(r"[\w-]+", query) if w.lower() not in {"and", "or", "not", "the", "of", "in", "for", "a"}]
    if not words:
        return []
    response = get("https://export.arxiv.org/api/query",
                   {"search_query": " AND ".join(f"all:{w}" for w in words[:6]), "max_results": limit, "sortBy": "relevance"})
    return parse(response.content) if response else []


def parse(feed: bytes) -> list[Record]:
    records = []
    for entry in feedparser.parse(feed).entries:
        if "/abs/" not in entry.get("id", ""):
            continue  # the API reports errors as entries
        identifier = re.sub(r"v\d+$", "", entry.id.split("/abs/")[-1])
        records.append(Record(
            title=clean_text(entry.title), authors=[flip_name(a.name) for a in entry.get("authors", [])],
            year=int(entry.published[:4]), journal=f"arXiv:{identifier}", publisher="arXiv",
            doi=clean_doi(entry.get("arxiv_doi")) or f"10.48550/arxiv.{identifier.lower()}",
            url=f"https://arxiv.org/abs/{identifier}", pdf_url=f"https://arxiv.org/pdf/{identifier}",
            abstract=clean_text(entry.get("summary")), source="arXiv", pub_type="preprint"))
    return records


def download_pdf(url: str) -> bytes | None:
    """Only arXiv is allowed, so a manipulated record cannot make the worker fetch other hosts."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in {"arxiv.org", "export.arxiv.org"}:
        return None
    response = get(url)
    if response is None:
        return None
    if len(response.content) > get_settings().max_upload_mb * 1024 * 1024 or not response.content.startswith(b"%PDF"):
        raise ServiceUnavailable("arXiv did not return a usable PDF.")
    return response.content
