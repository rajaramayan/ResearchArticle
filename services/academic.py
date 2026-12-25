"""Shared record type and HTTP access for the academic databases."""
from __future__ import annotations

import html
import re
import threading
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import urlparse

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from config import APP_VERSION, get_settings
from services.errors import ServiceUnavailable

# Minimum seconds between requests to each host, following each provider's guidance.
_SPACING = {"export.arxiv.org": 3.0, "arxiv.org": 3.0, "api.semanticscholar.org": 1.1, "eutils.ncbi.nlm.nih.gov": 0.4}
_last_call: dict[str, float] = {}
_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


@dataclass
class Record:
    """One publication exactly as a database returned it."""
    title: str
    authors: list[str] = field(default_factory=list)  # "Family, Given"
    year: int | None = None
    journal: str = ""
    volume: str = ""
    issue: str = ""
    pages: str = ""
    publisher: str = ""
    doi: str | None = None
    url: str = ""
    pdf_url: str = ""
    abstract: str = ""
    source: str = ""
    pub_type: str = ""

    @property
    def identity(self) -> str:
        return f"doi:{self.doi}" if self.doi else f"title:{normalize_title(self.title)[:380]}"

    @property
    def source_status(self) -> str:
        if not (self.title and self.authors and self.year):
            return "incomplete"
        return "verified" if self.doi or self.source in {"PubMed", "arXiv"} else "unverified"


def clean_text(value: str | None) -> str:
    value = re.sub(r"<[^>]+>", " ", html.unescape(value or ""))
    return re.sub(r"\s+", " ", value).strip()


def clean_doi(value: str | None) -> str | None:
    if not value:
        return None
    value = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", value.strip(), flags=re.IGNORECASE)
    if not re.match(r"10\.\d{4,9}/\S+", value):
        return None
    value = value.lower().rstrip(".,;")
    while value.endswith(")") and value.count(")") > value.count("("):  # ASCE identifiers end in a bracket of their own
        value = value[:-1].rstrip(".,;")
    return value


def normalize_title(value: str) -> str:
    return re.sub(r"\W+", " ", clean_text(value).lower()).strip()


def title_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_title(a), normalize_title(b)).ratio()


def family_name(author: str) -> str:
    return author.split(",")[0].strip() if "," in author else (author.split() or [""])[-1]


def flip_name(name: str) -> str:
    """'Ada B. Lovelace' becomes 'Lovelace, Ada B.'."""
    parts = clean_text(name).split()
    return f"{parts[-1]}, {' '.join(parts[:-1])}" if len(parts) > 1 else " ".join(parts)


def _transient(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError)


def _wait_turn(host: str) -> None:
    spacing = _SPACING.get(host, 0.1)
    with _guard:
        lock = _locks.setdefault(host, threading.Lock())
    with lock:
        delay = _last_call.get(host, 0) + spacing - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        _last_call[host] = time.monotonic()


@retry(retry=retry_if_exception(_transient), stop=stop_after_attempt(3),
       wait=wait_exponential_jitter(initial=2, max=20), reraise=True)
def _request(url: str, params: dict[str, Any] | None, headers: dict[str, str]) -> httpx.Response:
    _wait_turn(urlparse(url).hostname or "")
    response = httpx.get(url, params=params, headers=headers, timeout=30, follow_redirects=True)
    if response.status_code != 404:
        response.raise_for_status()
    return response


def get(url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> httpx.Response | None:
    """GET with rate spacing and retries. Returns None for 404."""
    contact = get_settings().academic_contact_email
    agent = f"ResearchAgentAI/{APP_VERSION}" + (f" (mailto:{contact})" if contact else "")
    try:
        response = _request(url, params, {"User-Agent": agent, **(headers or {})})
    except httpx.HTTPStatusError as exc:
        raise ServiceUnavailable(f"{urlparse(url).hostname} returned status {exc.response.status_code}.") from None
    except httpx.HTTPError as exc:
        raise ServiceUnavailable(f"{urlparse(url).hostname} could not be reached ({type(exc).__name__}).") from None
    return None if response.status_code == 404 else response
