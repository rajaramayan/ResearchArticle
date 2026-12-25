"""Final integrity verification: code checks first, then one consistency check by Claude."""
from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import func, select

from agents import knowledge as k
from agents.academic_reviewer import SectionKey
from agents.base import AgentContext, AgentResult, BaseAgent
from agents.reference_verifier import citation_problems
from database.models import IntegrityReport, Paper, Reference, ReviewerComment, RevisionRecord
from database.schema import session_scope
from monitoring.event_logger import log_event
from prompts.agent_prompts import INTEGRITY
from services.database_service import rows
from services.manuscript import DERIVED, MISSING, REFINABLE, TITLES, WRITTEN, cited_numbers, preservation_problems, unsupported_numbers


class Problem(BaseModel):
    severity: Literal["blocking", "warning"]
    section: SectionKey
    problem: str
    correction: str


class Consistency(BaseModel):
    problems: list[Problem] = Field(description="Empty when the manuscript is consistent")


def manuscript_hash(session, project_id: str) -> str:
    text = "\x00".join(f"{key}\x01{s.content}" for key, s in sorted(k.section_texts(session, project_id).items()))
    objectives = k.plan(session, project_id)
    return hashlib.sha256((text + objectives).encode()).hexdigest()


def code_checks(session, project_id: str) -> tuple[list[dict], list[str]]:
    """Returns issues and the list of checks that were made."""
    issues: list[dict] = []
    add = lambda kind, severity, section, text, fix="": issues.append(  # noqa: E731
        {"kind": kind, "severity": severity, "section": section, "problem": text, "correction": fix})
    sections = k.section_texts(session, project_id)
    for key in [*WRITTEN, "title", "abstract", "keywords"]:
        if key not in sections or not sections[key].content:
            add("structure", "blocking", key, f"The section {TITLES[key]} is empty.", "Write this section.")
    for key, problems in citation_problems(session, project_id).items():
        for problem in problems:
            add("citation", "blocking", key, problem, "Use a listed paper or remove the citation.")
    evidence = k.evidence(session, project_id)
    for key, section in sections.items():
        wrong = unsupported_numbers(section.content, evidence)
        if wrong:
            add("number", "blocking", key, f"These numbers cannot be traced to data, results or literature: {', '.join(wrong)}",
                "Remove or correct them. If a number is right, add it with its source to the research notes.")
        for marker in MISSING.findall(section.content):
            add("missing", "warning", key, marker, "The researcher needs to supply this.")
    for key in REFINABLE:
        record = session.scalar(select(RevisionRecord).where(
            RevisionRecord.project_id == project_id, RevisionRecord.section_key == key, RevisionRecord.kind == "humanization")
            .order_by(RevisionRecord.id.desc()).limit(1))
        if record and key in sections and sections[key].content == record.revised:
            for problem in preservation_problems(record.original, record.revised):
                add("refinement", "blocking", key, f"Language refinement changed protected content: {problem}", "Restore it.")
    numbers = {p.id: p.number for p in rows(session, Paper, project_id)}
    cited = set(cited_numbers(" ".join(s.content for s in sections.values())))
    checked = {numbers[r.paper_id]: r for r in rows(session, Reference, project_id)}
    for number in sorted(cited & set(numbers.values())):
        reference = checked.get(number)
        if reference is None or reference.status != "verified":
            state = reference.status.replace("_", " ") if reference else "not checked"
            add("reference", "warning", "references", f"[@P{number}] is {state}." + (f" {'; '.join(reference.issues)}" if reference else ""),
                "Check this reference by hand.")
    if not cited:
        add("reference", "warning", "references", "The manuscript has no citations.")
    unresolved = rows(session, ReviewerComment, project_id, ReviewerComment.status == "unresolved", ReviewerComment.severity == "major")
    last = session.scalar(select(func.max(ReviewerComment.round)).where(ReviewerComment.project_id == project_id)) or 0
    for comment in unresolved:
        if comment.round == last:
            add("review", "warning", comment.section_key or "discussion", f"Unresolved major reviewer comment: {comment.comment}")
    return issues, ["All sections present", "Every citation matches a stored paper", "Numbers traceable to evidence",
                    "Protected content unchanged by refinement", "Reference registry status", "Reviewer comments"]


class IntegrityVerifier(BaseAgent):
    name, stage, role = "Final Integrity Verification", "integrity", INTEGRITY

    def execute(self, ctx: AgentContext) -> AgentResult:
        with session_scope() as session:
            issues, checks = code_checks(session, ctx.project_id)
            digest = manuscript_hash(session, ctx.project_id)
            pairs = []
            sections = k.section_texts(session, ctx.project_id)
            for record in rows(session, RevisionRecord, ctx.project_id, RevisionRecord.kind == "humanization"):
                if record.section_key in sections and sections[record.section_key].content == record.revised:
                    pairs.append(f"## {TITLES[record.section_key]} before refinement\n{record.original}")
            context = k.join(k.brief(session, ctx.project_id), k.plan(session, ctx.project_id), k.papers(session, ctx.project_id),
                             k.methodology(session, ctx.project_id), k.results(session, ctx.project_id))
            manuscript = k.manuscript(session, ctx.project_id)
        answer = self.ask(ctx, k.join("Check this manuscript.", manuscript, "# Text before language refinement\n" + "\n\n".join(pairs) if pairs else ""),
                          Consistency, context)
        issues += [{"kind": "consistency", "severity": p.severity, "section": p.section, "problem": p.problem, "correction": p.correction}
                   for p in answer.problems]
        blocking = [i for i in issues if i["severity"] == "blocking"]
        citation = sum(i["kind"] == "citation" for i in blocking)
        with session_scope() as session:
            session.add(IntegrityReport(project_id=ctx.project_id, passed=not blocking, issues=issues, checks=[*checks, "Scientific consistency"]))
            if len(blocking) > citation:
                last = session.scalar(select(func.max(ReviewerComment.round)).where(ReviewerComment.project_id == ctx.project_id)) or 1
                for old in rows(session, ReviewerComment, ctx.project_id, ReviewerComment.source == "integrity", ReviewerComment.status == "open"):
                    old.status = "superseded"
                session.add_all(ReviewerComment(project_id=ctx.project_id, round=last, source="integrity", severity="major", category=i["kind"],
                                                section_key=i["section"], comment=i["problem"], recommendation=i["correction"])
                                for i in blocking if i["kind"] != "citation" and i["section"] not in DERIVED)
            log_event(session, ctx.project_id, "INTEGRITY_CHECK_COMPLETED", "Passed." if not blocking else f"{len(blocking)} blocking problems.",
                      agent=self.name, status="completed" if not blocking else "failed")
        return AgentResult(f"Integrity check {'passed' if not blocking else 'did not pass'}: {len(blocking)} blocking problems, "
                           f"{len(issues) - len(blocking)} warnings.", [f"Problem: {i['problem']}" for i in blocking[:3]],
                           {"passed": not blocking, "citation_issues": citation, "other_issues": len(blocking) - citation, "hash": digest})
