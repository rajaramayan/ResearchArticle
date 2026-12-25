"""OpenAlex search."""
from __future__ import annotations

from typing import Any

from config import get_settings, secret
from services.academic import Record, clean_doi, clean_text, flip_name, get


def _abstract(index: dict[str, list[int]] | None) -> str:
    if not index:
        return ""
    words = sorted((position, word) for word, positions in index.items() for position in positions)
    return clean_text(" ".join(word for _, word in words))


def _parse(item: dict[str, Any]) -> Record:
    location = item.get("primary_location") or {}
    source = location.get("source") or {}
    biblio = item.get("biblio") or {}
    pages = "-".join(p for p in dict.fromkeys([biblio.get("first_page"), biblio.get("last_page")]) if p)
    return Record(title=clean_text(item.get("title")),
                  authors=[flip_name((a.get("author") or {}).get("display_name") or "") for a in item.get("authorships", [])],
                  year=item.get("publication_year"), journal=source.get("display_name") or "",
                  volume=biblio.get("volume") or "", issue=biblio.get("issue") or "", pages=pages,
                  publisher=source.get("host_organization_name") or "", doi=clean_doi(item.get("doi")),
                  url=location.get("landing_page_url") or item.get("id", ""), pdf_url=location.get("pdf_url") or "",
                  abstract=_abstract(item.get("abstract_inverted_index")), source="OpenAlex", pub_type=item.get("type") or "")


def search(query: str, limit: int = 20) -> list[Record]:
    settings = get_settings()
    params: dict[str, Any] = {"search": query, "per-page": limit, "filter": "is_retracted:false"}
    if secret(settings.openalex_api_key):
        params["api_key"] = secret(settings.openalex_api_key)
    if settings.academic_contact_email:
        params["mailto"] = settings.academic_contact_email
    response = get("https://api.openalex.org/works", params)
    return [_parse(i) for i in response.json().get("results", []) if i.get("title")] if response else []
