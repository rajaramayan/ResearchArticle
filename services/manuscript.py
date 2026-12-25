"""Manuscript structure and the code-level checks for citations, numbers and protected content."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable

SECTIONS: list[tuple[str, str]] = [
    ("title", "Title"), ("abstract", "Abstract"), ("keywords", "Keywords"), ("introduction", "Introduction"),
    ("background", "Background"), ("literature_review", "Literature Review"), ("research_gap", "Research Gap"),
    ("objectives", "Research Objectives"), ("questions", "Research Questions"), ("hypotheses", "Hypotheses"),
    ("methodology", "Research Methodology"), ("experimental_setup", "Experimental Setup"), ("results", "Results"),
    ("discussion", "Discussion"), ("limitations", "Limitations"), ("future_work", "Future Research Directions"),
    ("conclusion", "Conclusion"), ("references", "References"),
]
TITLES = dict(SECTIONS)
# Built from approved records instead of being written by the model.
DERIVED = {"objectives", "questions", "hypotheses", "references"}
FRONT = {"title", "abstract", "keywords"}
WRITTEN = [k for k, _ in SECTIONS if k not in DERIVED and k not in FRONT]
REFINABLE = [*WRITTEN, "abstract"]

CITATION = re.compile(r"\[(@P\d+(?:\s*[;,]\s*@P\d+)*)\]")
TOKEN = re.compile(r"\{\{(table|figure):(\d+)\}\}")
DISPLAY_MATH = re.compile(r"\$\$.+?\$\$", re.DOTALL)
INLINE_MATH = re.compile(r"(?<![\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\d)")
NUMBER = re.compile(r"(?<![\w.])[-−]?\d+(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-−]?\d+(?:\.\d+)?")
MISSING = re.compile(r"\[MISSING:[^\]]*\]")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)


def cited_numbers(text: str) -> list[int]:
    """Paper numbers in order of first citation."""
    found = [int(n) for group in CITATION.findall(text) for n in re.findall(r"\d+", group)]
    return list(dict.fromkeys(found))


def stray_citations(text: str) -> list[str]:
    """Citations typed by hand, which cannot be traced to a stored paper."""
    text = CITATION.sub("", text)
    patterns = [r"\([A-Z][\w'’-]+(?: et al\.?| (?:and|&) [A-Z][\w'’-]+)?,? (?:19|20)\d{2}[a-z]?\)",
                r"\b[A-Z][\w'’-]+ et al\.?,? \((?:19|20)\d{2}[a-z]?\)", r"\[\d{1,3}(?:\s*[,–-]\s*\d{1,3})*\]", r"\[?@P\d+\]?"]
    return [m for p in patterns for m in re.findall(p, text)]


def numbers(text: str) -> Counter[str]:
    text = TOKEN.sub(" ", CITATION.sub(" ", text))
    return Counter(n.replace(",", "").replace("−", "-") for n in NUMBER.findall(text))


def protected(text: str) -> dict[str, Counter[str]]:
    plain = DISPLAY_MATH.sub(" ", text)
    return {
        "citations": Counter(n for g in CITATION.findall(text) for n in re.findall(r"P\d+", g)),
        "numbers": numbers(text),
        "equations": Counter(re.sub(r"\s+", "", e) for e in DISPLAY_MATH.findall(text) + INLINE_MATH.findall(plain)),
        "table rows": Counter(re.sub(r"\s+", " ", r.strip()) for r in TABLE_ROW.findall(text)),
        "table and figure markers": Counter(m.group() for m in TOKEN.finditer(text)),
        "missing-information markers": Counter(MISSING.findall(text)),
    }


def preservation_problems(original: str, refined: str) -> list[str]:
    """What a language edit changed that it must not change."""
    before, after = protected(original), protected(refined)
    problems = []
    for name in before:
        lost, added = before[name] - after[name], after[name] - before[name]
        if lost:
            problems.append(f"{name} removed: {', '.join(list(lost)[:5])}")
        if added:
            problems.append(f"{name} added: {', '.join(list(added)[:5])}")
    return problems


def _values(text: str) -> set[float]:
    return {abs(float(n)) for n in numbers(text)}


def unsupported_numbers(text: str, evidence: Iterable[str]) -> list[str]:
    """Decimals and percentages that match no evidence value, allowing for rounding and percentages.

    Whole numbers without a percent sign are skipped: years, counts and list numbers would drown real problems.
    """
    known: set[float] = set()
    for item in evidence:
        known |= _values(item)
    known |= {v * 100 for v in known}
    text = TOKEN.sub(" ", CITATION.sub(" ", INLINE_MATH.sub(" ", DISPLAY_MATH.sub(" ", text))))
    problems = []
    for match in NUMBER.finditer(text):
        raw = match.group().replace(",", "").replace("−", "-")
        percent = re.match(r"\s?(%|per ?cent)", text[match.end():])
        if "." not in raw and not percent:
            continue
        value, places = abs(float(raw)), len(raw.split(".")[1]) if "." in raw else 0
        if not any(abs(value - k) <= 0.5 * 10 ** -places + 1e-9 for k in known):
            problems.append(match.group() + ("%" if percent else ""))
    return list(dict.fromkeys(problems))


def markdown_table(content: dict[str, Any]) -> str:
    cell = lambda v: "–" if v is None else str(v).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    lines = ["| " + " | ".join(map(cell, content["columns"])) + " |", "|" + "---|" * len(content["columns"])]
    return "\n".join(lines + ["| " + " | ".join(map(cell, row)) + " |" for row in content["rows"]])


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", TOKEN.sub("", CITATION.sub("", text))))
