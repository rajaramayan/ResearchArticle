"""Builds the text an agent sees from this project's stored records."""
from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from database import models as m
from services.database_service import latest, require_project, rows
from services.manuscript import DERIVED, SECTIONS, markdown_table
from services.pdf_service import retrieve
from services.security import untrusted


def brief(session: Session, project_id: str) -> str:
    p = require_project(session, project_id)
    fields = {"Title": p.title, "Topic": p.topic, "Domain": p.domain, "Description": p.description,
              "Researcher's objectives": p.initial_objectives, "Research type": p.research_type, "Target venue": p.target_venue}
    text = "# Project brief\n" + "\n".join(f"{k}: {v}" for k, v in fields.items() if v)
    notes = rows(session, m.ResearchNote, project_id)
    if notes:
        text += "\n\n# Researcher's notes\n" + "\n".join(f"- {n.text}" for n in notes)
    return text


def plan(session: Session, project_id: str) -> str:
    record = latest(session, m.ResearchPlan, project_id)
    if not record:
        return ""
    parts = [f"# Research plan\nProblem: {record.problem}\nSignificance: {record.significance}",
             "Expected contributions:\n" + "\n".join(f"- {c}" for c in record.contributions)]
    for kind, title in (("objective", "Objectives"), ("question", "Research questions"), ("hypothesis", "Hypotheses")):
        items = rows(session, m.ResearchObjective, project_id, m.ResearchObjective.kind == kind, order=m.ResearchObjective.position)
        if items:
            parts.append(f"{title}:\n" + "\n".join(f"{i}. {x.text}" for i, x in enumerate(items, 1)))
    return "\n\n".join(parts)


def selected_papers(session: Session, project_id: str) -> list[m.Paper]:
    return rows(session, m.Paper, project_id, m.Paper.selected.is_(True), order=m.Paper.number)


def papers(session: Session, project_id: str) -> str:
    findings = {f.paper_id: f for f in rows(session, m.LiteratureFinding, project_id)}
    parts = ["# Papers you may cite"]
    for p in selected_papers(session, project_id):
        first = p.authors[0].split(",")[0] if p.authors else "Unknown author"
        lines = [f"Title: {p.title}", f"First author and year: {first}, {p.year or 'unknown'}", f"Theme: {p.theme}"]
        f = findings.get(p.id)
        if f:
            lines += [f"Summary: {f.summary}", f"Methods: {f.methods}", f"Findings: {f.findings}", f"Limitations: {f.limitations}"]
        else:
            lines.append(f"Abstract: {p.abstract[:1500]}")
        parts.append(f"[@P{p.number}]\n" + untrusted(f"P{p.number}", "\n".join(lines)))
    return "\n\n".join(parts)


def passages(session: Session, project_id: str, query: str, limit: int = 8) -> str:
    found = retrieve(session, project_id, query, limit)
    if not found:
        return ""
    return "# Relevant passages from full texts\n" + "\n\n".join(
        f"[@P{p.number}], page {c.page}\n" + untrusted(f"P{p.number} page {c.page}", c.text) for p, c in found)


def review(session: Session, project_id: str) -> str:
    record = latest(session, m.LiteratureReview, project_id)
    return f"# Literature review\n{record.content}" if record else ""


def gaps(session: Session, project_id: str) -> str:
    items = rows(session, m.ResearchGap, project_id)
    if not items:
        return ""
    return "# Research gaps\n" + "\n".join(
        f"{i}. ({g.kind}; {'supported by literature' if g.status == 'supported' else 'hypothesis needing investigation'}) "
        f"{g.description} Significance: {g.significance} Proposed contribution: {g.contribution} "
        f"Evidence: {g.evidence} {' '.join(f'[@P{n}]' for n in g.paper_numbers)}" for i, g in enumerate(items, 1))


def methodology(session: Session, project_id: str) -> str:
    record = latest(session, m.Methodology, project_id)
    return "# Methodology (proposed)\n" + _outline(record.content) if record else ""


def _outline(content: dict[str, Any]) -> str:
    lines = []
    for key, value in content.items():
        title = key.replace("_", " ").capitalize()
        if isinstance(value, list):
            lines.append(f"{title}:")
            lines += [f"- {v['name']}: {v['rationale']}" if isinstance(v, dict) else f"- {v}" for v in value]
        else:
            lines.append(f"{title}: {value}")
    return "\n".join(lines)


def datasets(session: Session, project_id: str) -> str:
    items = rows(session, m.Dataset, project_id)
    if not items:
        return "# Datasets\nThe researcher has not supplied a dataset."
    parts = ["# Datasets"]
    for d in items:
        columns = "\n".join(str({k: v for k, v in c.items()}) for c in d.profile.get("columns", [])[:80])
        parts.append(untrusted(d.name, f"Rows: {d.profile.get('rows')}\nDuplicate rows: {d.profile.get('duplicates')}\nColumns:\n{columns}"))
    return "\n".join(parts)


def has_results(session: Session, project_id: str) -> bool:
    return bool(session.scalar(select(m.ExperimentResult.id).where(
        m.ExperimentResult.project_id == project_id, m.ExperimentResult.kind == "table").limit(1)))


def results(session: Session, project_id: str) -> str:
    items = rows(session, m.ExperimentResult, project_id)
    if not items:
        return "# Results\nNo results exist. No experiment has been completed."
    parts = ["# Completed results"]
    for r in items:
        source = "computed by the software" if r.origin == "computed" else "provided by the researcher"
        if r.kind == "table":
            parts.append(f"Marker {{{{table:{r.id}}}}} ({source}): {r.title}\n" + untrusted(f"table {r.id}", markdown_table(r.content)))
        elif r.kind == "figure":
            parts.append(f"Marker {{{{figure:{r.id}}}}} ({source}): {r.title}")
        else:
            parts.append(f"{r.title}: {r.content.get('text', '')}")
    return "\n\n".join(parts)


def manuscript(session: Session, project_id: str, skip: str = "") -> str:
    content = {s.key: s.content for s in rows(session, m.ManuscriptSection, project_id)}
    return "# Manuscript\n" + "\n\n".join(f"## {title} (section key: {key})\n{content[key]}" for key, title in SECTIONS
                                          if content.get(key) and key != skip)


def evidence(session: Session, project_id: str) -> list[str]:
    """Everything a number in the manuscript may legitimately come from."""
    texts = [brief(session, project_id), plan(session, project_id), methodology(session, project_id),
             datasets(session, project_id), results(session, project_id)]
    for p in selected_papers(session, project_id):
        texts += [p.title, p.abstract]
    texts += session.scalars(select(m.DocumentChunk.text).join(m.Paper, m.Paper.id == m.DocumentChunk.paper_id).where(
        m.DocumentChunk.project_id == project_id, m.Paper.selected.is_(True)))
    return texts


def join(*parts: str) -> str:
    return "\n\n".join(p for p in parts if p)


def section_texts(session: Session, project_id: str) -> dict[str, m.ManuscriptSection]:
    return {s.key: s for s in rows(session, m.ManuscriptSection, project_id) if s.key not in DERIVED}
