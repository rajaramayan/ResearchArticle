"""Semantic Scholar search. Works without a key, but is often rate limited."""
from __future__ import annotations

from config import get_settings, secret
from services.academic import Record, clean_doi, clean_text, flip_name, get

FIELDS = "title,authors,year,venue,externalIds,abstract,url,openAccessPdf,publicationTypes,journal"


def search(query: str, limit: int = 20) -> list[Record]:
    key = secret(get_settings().semantic_scholar_api_key)
    response = get("https://api.semanticscholar.org/graph/v1/paper/search",
                   {"query": query, "limit": limit, "fields": FIELDS}, {"x-api-key": key} if key else None)
    if not response:
        return []
    records = []
    for item in response.json().get("data") or []:
        journal, ids = item.get("journal") or {}, item.get("externalIds") or {}
        doi = clean_doi(ids.get("DOI")) or (f"10.48550/arxiv.{ids['ArXiv'].lower()}" if ids.get("ArXiv") else None)
        records.append(Record(
            title=clean_text(item.get("title")), authors=[flip_name(a.get("name") or "") for a in item.get("authors") or []],
            year=item.get("year"), journal=journal.get("name") or item.get("venue") or "",
            volume=clean_text(journal.get("volume")), pages=clean_text(journal.get("pages")), doi=doi,
            url=item.get("url") or "", pdf_url=(item.get("openAccessPdf") or {}).get("url") or "",
            abstract=clean_text(item.get("abstract")), source="Semantic Scholar",
            pub_type=", ".join(item.get("publicationTypes") or [])))
    return [r for r in records if r.title]
