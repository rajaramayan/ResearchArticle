"""PubMed search through NCBI E-utilities."""
from __future__ import annotations

import re
from typing import Any

from defusedxml import ElementTree

from config import get_settings, secret
from services.academic import Record, clean_doi, clean_text, get

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _params(**values: Any) -> dict[str, Any]:
    settings = get_settings()
    values |= {"db": "pubmed", "tool": "ResearchAgentAI"}
    if settings.academic_contact_email:
        values["email"] = settings.academic_contact_email
    if secret(settings.ncbi_api_key):
        values["api_key"] = secret(settings.ncbi_api_key)
    return values


def search(query: str, limit: int = 20) -> list[Record]:
    found = get(f"{BASE}/esearch.fcgi", _params(term=query, retmax=limit, retmode="json", sort="relevance"))
    ids = found.json().get("esearchresult", {}).get("idlist", []) if found else []
    if not ids:
        return []
    response = get(f"{BASE}/efetch.fcgi", _params(id=",".join(ids), retmode="xml"))
    return parse(response.content) if response else []


def parse(xml: bytes) -> list[Record]:
    text = lambda node: clean_text("".join(node.itertext())) if node is not None else ""  # noqa: E731
    records = []
    for article in ElementTree.fromstring(xml).iter("PubmedArticle"):
        body = article.find(".//Article")
        if body is None:
            continue
        authors = []
        for author in body.findall(".//AuthorList/Author"):
            family, given = text(author.find("LastName")), text(author.find("ForeName"))
            authors.append(f"{family}, {given}" if given else family or text(author.find("CollectiveName")))
        date = body.find(".//JournalIssue/PubDate")
        year = re.search(r"\d{4}", text(date)) if date is not None else None
        doi = next((clean_doi(text(i)) for i in article.findall("./PubmedData/ArticleIdList/ArticleId")
                    if i.get("IdType") == "doi"), None)
        pmid = text(article.find(".//MedlineCitation/PMID"))
        records.append(Record(
            title=text(body.find("ArticleTitle")).rstrip("."), authors=[a for a in authors if a],
            year=int(year.group()) if year else None, journal=text(body.find(".//Journal/Title")),
            volume=text(body.find(".//JournalIssue/Volume")), issue=text(body.find(".//JournalIssue/Issue")),
            pages=text(body.find(".//Pagination/MedlinePgn")), doi=doi,
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            abstract=" ".join(text(a) for a in body.findall(".//Abstract/AbstractText")),
            source="PubMed", pub_type="journal-article"))
    return [r for r in records if r.title]
