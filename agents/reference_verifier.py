"""Agent 8: Citation and Reference Verification. Statuses come from registry lookups, not from the model."""
from __future__ import annotations

from datetime import timedelta

from pydantic import BaseModel, Field

from agents import knowledge as k
from agents.base import AgentContext, AgentResult, BaseAgent
from agents.paper_writer import save_section
from database.models import ManuscriptSection, Paper, Reference, utcnow
from database.schema import session_scope
from prompts.agent_prompts import CORRECTION
from services import crossref_service
from services.academic import Record, family_name, normalize_title, title_similarity
from services.database_service import rows
from services.errors import ServiceUnavailable
from services.manuscript import DERIVED, TITLES, cited_numbers, stray_citations

RECHECK_AFTER = timedelta(days=7)
FILLABLE = ("journal", "volume", "issue", "pages", "publisher", "url")


def citation_problems(session, project_id: str) -> dict[str, list[str]]:
    """In-text citations without a matching reference, by section."""
    valid = {p.number for p in rows(session, Paper, project_id)}
    problems = {}
    for section in rows(session, ManuscriptSection, project_id):
        if section.key in DERIVED:
            continue
        found = [f"[@P{n}] has no matching paper" for n in cited_numbers(section.content) if n not in valid]
        found += [f"'{c}' is not linked to a stored paper" for c in stray_citations(section.content)]
        if found:
            problems[section.key] = found
    return problems


def compare(paper: Paper, record: Record) -> list[str]:
    """Differences between our details and the registry's."""
    issues = []
    short, long = sorted((normalize_title(paper.title), normalize_title(record.title)), key=len)
    # One source may leave out the subtitle.
    if title_similarity(paper.title, record.title) < 0.85 and not (len(short) > 20 and long.startswith(short)):
        issues.append(f"The registered title is different: {record.title}")
    if paper.year and record.year and abs(paper.year - record.year) > 1:
        issues.append(f"The registered year is {record.year}, not {paper.year}")
    if paper.authors and record.authors:
        ours, theirs = normalize_title(family_name(paper.authors[0])), normalize_title(" ".join(record.authors))
        if ours and ours not in theirs:
            issues.append(f"The first author {paper.authors[0]} is not in the registered author list")
    return issues


def verify_paper(paper: Paper) -> tuple[str, str, list[str]]:
    """Returns status, the source that was checked and any issues. Fills empty fields from a matching record."""
    record, note = None, []
    if paper.doi:
        record = crossref_service.lookup_doi(paper.doi)
        if record is None:
            return "unverified", "Crossref and DataCite", [f"The DOI {paper.doi} is not registered"]
    elif paper.source != "PubMed":
        for candidate in crossref_service.search(paper.title, 3):
            if title_similarity(paper.title, candidate.title) >= 0.95 and not compare(paper, candidate):
                record, note = candidate, ["The DOI was added after matching the title, author and year"]
                paper.doi = candidate.doi
                break
    if record is None:
        complete = bool(paper.title and paper.authors and paper.year)
        if paper.source == "PubMed" and complete:
            return "verified", "PubMed", []  # these details came directly from the PubMed record
        return ("unverified" if complete else "incomplete"), "Crossref", ["No matching registry record was found"]
    issues = compare(paper, record)
    if issues:
        return "partially_verified", record.source, issues
    paper.authors, paper.year = paper.authors or record.authors, paper.year or record.year
    for name in FILLABLE:
        if not getattr(paper, name):
            setattr(paper, name, getattr(record, name))
    if not (paper.title and paper.authors and paper.year):
        return "incomplete", record.source, ["Author or year is missing from the registry record"]
    paper.source_status = "verified"
    return "verified", record.source, note


class ReferenceVerifier(BaseAgent):
    name, stage = "Citation and Reference Verification Agent", "verification"

    def execute(self, ctx: AgentContext) -> AgentResult:
        with session_scope() as session:
            text = " ".join(s.content for s in rows(session, ManuscriptSection, ctx.project_id))
            papers = {p.number: p.id for p in rows(session, Paper, ctx.project_id)}
            cited = [papers[n] for n in cited_numbers(text) if n in papers]
            recent = {r.paper_id for r in rows(session, Reference, ctx.project_id) if r.status == "verified"
                      and r.checked_at and utcnow() - r.checked_at < RECHECK_AFTER}
            for reference in rows(session, Reference, ctx.project_id):
                reference.cited = reference.paper_id in cited
        failures = 0
        for paper_id in cited:
            if paper_id in recent:
                continue
            ctx.check()
            with session_scope() as session:
                paper = session.get(Paper, paper_id)
                try:
                    status, source, issues = verify_paper(paper)
                    checked = utcnow()
                except ServiceUnavailable as exc:
                    failures += 1
                    status, source, issues, checked = "unverified", "", [f"Could not be checked: {exc}"], None
                reference = next(iter(rows(session, Reference, ctx.project_id, Reference.paper_id == paper_id)), None)
                if reference is None:
                    reference = Reference(project_id=ctx.project_id, paper_id=paper_id)
                    session.add(reference)
                reference.status, reference.checked_against, reference.issues = status, source, issues
                reference.checked_at, reference.cited = checked, True
        if failures and failures == len(cited):
            raise ServiceUnavailable("The reference registries could not be reached.")
        with session_scope() as session:
            problems = citation_problems(session, ctx.project_id)
            counts: dict[str, int] = {}
            for reference in rows(session, Reference, ctx.project_id, Reference.cited.is_(True)):
                counts[reference.status] = counts.get(reference.status, 0) + 1
            uncited = len({p.id for p in k.selected_papers(session, ctx.project_id)} - set(cited))
        total = sum(len(v) for v in problems.values())
        states = ", ".join(f"{n} {s.replace('_', ' ')}" for s, n in sorted(counts.items())) or "no references"
        return AgentResult(f"References checked: {states}. {total} in-text citation problems. {uncited} selected papers are not cited.",
                           signals={"citation_errors": total})


class Corrected(BaseModel):
    content: str = Field(min_length=1)


class ReferenceCorrector(BaseAgent):
    """Repairs sections whose citations do not match a stored paper."""
    name, stage, role = "Citation and Reference Verification Agent", "verification", CORRECTION

    def execute(self, ctx: AgentContext) -> AgentResult:
        with session_scope() as session:
            problems = citation_problems(session, ctx.project_id)
            sections = k.section_texts(session, ctx.project_id)
            texts = {key: sections[key].content for key in problems if not sections[key].approved}
            context = k.papers(session, ctx.project_id)
        for key, content in texts.items():
            answer = self.ask_cited(ctx, "Correct this section.\n\nProblems:\n- " + "\n- ".join(problems[key]) + f"\n\nSection:\n{content}",
                                    Corrected, lambda a: a.content, context)
            with session_scope() as session:
                save_section(session, ctx.project_id, key, answer.content, "correction", "; ".join(problems[key]))
        locked = [TITLES[key] for key in problems if key not in texts]
        return AgentResult(f"Citations corrected in {len(texts)} sections." + (f" Locked sections not changed: {', '.join(locked)}." if locked else ""))
