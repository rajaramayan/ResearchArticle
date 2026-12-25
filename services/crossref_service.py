"""Crossref search and DOI lookup, with DataCite for DOIs registered there (such as arXiv)."""
from __future__ import annotations

from typing import Any
from urllib.parse import quote

from config import get_settings
from services.academic import Record, clean_doi, clean_text, get

API = "https://api.crossref.org/works"


def _params(**values: Any) -> dict[str, Any]:
    contact = get_settings().academic_contact_email
    return values | ({"mailto": contact} if contact else {})


def _parse(item: dict[str, Any]) -> Record:
    year = None
    for key in ("published-print", "published-online", "published", "issued"):
        parts = (item.get(key) or {}).get("date-parts") or [[None]]
        if parts[0] and parts[0][0]:
            year = int(parts[0][0])
            break
    authors = [", ".join(p for p in (a.get("family"), a.get("given")) if p) or a.get("name", "")
               for a in item.get("author", [])]
    first = lambda key: clean_text((item.get(key) or [""])[0])  # noqa: E731
    title = first("title")
    if first("subtitle") and first("subtitle").lower() not in title.lower():
        title = f"{title}: {first('subtitle')}"
    return Record(title=title, authors=[clean_text(a) for a in authors if a], year=year,
                  journal=first("container-title"), volume=item.get("volume", ""), issue=item.get("issue", ""),
                  pages=item.get("page", "") or item.get("article-number", ""), publisher=clean_text(item.get("publisher")),
                  doi=clean_doi(item.get("DOI")), url=item.get("URL", ""), abstract=clean_text(item.get("abstract")),
                  source="Crossref", pub_type=item.get("type", ""))


def search(query: str, limit: int = 20) -> list[Record]:
    response = get(API, _params(**{"query.bibliographic": query, "rows": limit,
                                   "filter": "type:journal-article,type:proceedings-article,type:posted-content,type:book-chapter"}))
    return [_parse(i) for i in response.json()["message"]["items"] if i.get("title")] if response else []


def lookup_doi(doi: str) -> Record | None:
    """Authoritative registration record for a DOI, or None if it is not registered."""
    response = get(f"{API}/{quote(doi, safe='')}", _params())
    if response:
        return _parse(response.json()["message"])
    return _datacite(doi)


def _datacite(doi: str) -> Record | None:
    response = get(f"https://api.datacite.org/dois/{quote(doi, safe='')}")
    if not response:
        return None
    data = response.json()["data"]["attributes"]
    return Record(title=clean_text((data.get("titles") or [{}])[0].get("title")),
                  authors=[clean_text(c.get("name")) for c in data.get("creators", [])],
                  year=data.get("publicationYear"), publisher=clean_text(str(data.get("publisher") or "")),
                  doi=clean_doi(data.get("doi")), url=data.get("url") or "", source="DataCite",
                  pub_type=(data.get("types") or {}).get("resourceTypeGeneral") or "")
