"""Agent 10: Manuscript Revision and the response to reviewers."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from agents import knowledge as k
from agents.academic_reviewer import SectionKey
from agents.base import AgentContext, AgentResult, BaseAgent
from agents.paper_writer import save_section
from database.models import ReviewerComment
from database.schema import session_scope
from prompts.agent_prompts import REVISION
from services.database_service import require_project, rows
from services.manuscript import DERIVED, TITLES, unsupported_numbers


class Response(BaseModel):
    comment_id: int
    outcome: Literal["addressed", "unresolved"]
    response: str = Field(description="What was changed and why, or what is needed")


class Revised(BaseModel):
    content: str = Field(min_length=1, description="The complete revised section")
    responses: list[Response]


class Assignment(BaseModel):
    comment_id: int
    section: SectionKey


class Assignments(BaseModel):
    assignments: list[Assignment]


class RevisionAgent(BaseAgent):
    name, stage, role = "Manuscript Revision Agent", "revision", REVISION

    def execute(self, ctx: AgentContext) -> AgentResult:
        self._assign(ctx)
        with session_scope() as session:
            comments = rows(session, ReviewerComment, ctx.project_id, ReviewerComment.status == "open")
            sections = k.section_texts(session, ctx.project_id)
            texts = {key: s.content for key, s in sections.items() if s.content and not s.approved}
            evidence_context = k.join(k.plan(session, ctx.project_id), k.papers(session, ctx.project_id),
                                      k.methodology(session, ctx.project_id), k.results(session, ctx.project_id))
            evidence = k.evidence(session, ctx.project_id)
        groups: dict[str, list[ReviewerComment]] = {}
        for comment in comments:
            groups.setdefault(comment.section_key, []).append(comment)
        changed = 0
        for key, group in groups.items():
            if key not in texts:
                reason = ("This part comes from the plan approved by the researcher, so it was not changed automatically." if key in DERIVED
                          else "The researcher has approved and locked this section, or it has no text.")
                self._record(group, {c.id: ("unresolved", reason) for c in group})
                continue
            listing = "\n".join(f"Comment {c.id} ({c.severity}, {c.category}): {c.comment} Recommendation: {c.recommendation}" for c in group)
            with session_scope() as session:
                manuscript = k.manuscript(session, ctx.project_id, skip=key)

            def sourced(answer: Revised) -> list[str]:
                wrong = unsupported_numbers(answer.content, evidence)
                return [f"these numbers are not in the material: {', '.join(wrong)}"] if wrong else []

            answer = self.ask_cited(
                ctx, f"Revise the section '{TITLES[key]}' and answer every comment.\n\n{listing}\n\n# Section to revise\n{texts[key]}\n\n"
                f"# Rest of the manuscript, for consistency\n{manuscript}", Revised, lambda a: a.content, evidence_context, extra_check=sourced)
            with session_scope() as session:
                save_section(session, ctx.project_id, key, answer.content, "revision", listing)
            changed += answer.content.strip() != texts[key].strip()
            replies = {r.comment_id: (r.outcome, r.response) for r in answer.responses}
            self._record(group, {c.id: replies.get(c.id, ("unresolved", "The revision did not answer this comment.")) for c in group})
        with session_scope() as session:
            ids = {c.id for c in comments}
            unresolved = [c for c in rows(session, ReviewerComment, ctx.project_id) if c.id in ids and c.status == "unresolved"]
        return AgentResult(f"{changed} sections revised; {len(comments) - len(unresolved)} comments addressed, {len(unresolved)} unresolved.",
                           [f"Unresolved: {c.comment}" for c in unresolved[:3]], {"unresolved": len(unresolved)})

    def _assign(self, ctx: AgentContext) -> None:
        """Comments written by the researcher may not name a section."""
        with session_scope() as session:
            loose = {c.id: c.comment for c in rows(session, ReviewerComment, ctx.project_id, ReviewerComment.status == "open",
                                                   ReviewerComment.section_key == "")}
            if not loose:
                return
            context = k.manuscript(session, ctx.project_id)
        answer = self.ask(ctx, "Choose the section that should change for each comment.\n" + "\n".join(f"Comment {i}: {t}" for i, t in loose.items()),
                          Assignments, context)
        chosen = {a.comment_id: a.section for a in answer.assignments}
        with session_scope() as session:
            for comment_id in loose:
                session.get(ReviewerComment, comment_id).section_key = chosen.get(comment_id, "discussion")

    @staticmethod
    def _record(group: list[ReviewerComment], replies: dict[int, tuple[str, str]]) -> None:
        with session_scope() as session:
            for comment in group:
                row = session.get(ReviewerComment, comment.id)
                row.status, row.response = replies[comment.id]


def response_document(session, project_id: str) -> str:
    """Response-to-reviewers letter in Markdown, from the stored comments and answers."""
    project = require_project(session, project_id)
    comments = rows(session, ReviewerComment, project_id, ReviewerComment.status != "superseded",
                    order=ReviewerComment.round * 100000 + ReviewerComment.id)
    lines = [f"# Response to Reviewers: {project.title}"]
    current = 0
    for index, c in enumerate(comments, 1):
        if c.round != current:
            current = c.round
            lines.append(f"## Round {current}")
        lines += [f"### Comment {index} ({c.severity}, {TITLES.get(c.section_key, 'General')})", c.comment,
                  f"**Response:** {c.response or 'Not answered yet.'}", f"**Status:** {c.status}"]
    return "\n\n".join(lines) + "\n"
