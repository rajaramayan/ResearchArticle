"""Agent 9: Academic Peer Review."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, create_model

from agents import knowledge as k
from agents.base import AgentContext, AgentResult, BaseAgent
from database.models import Paper, Reference, ReviewerComment, ReviewSummary
from database.schema import session_scope
from prompts.agent_prompts import REVIEWER
from services.database_service import rows

SectionKey = Literal["title", "abstract", "keywords", "introduction", "background", "literature_review", "research_gap", "objectives",
                     "questions", "hypotheses", "methodology", "experimental_setup", "results", "discussion", "limitations",
                     "future_work", "conclusion", "references"]
Category = Literal["originality", "significance", "objectives", "literature review", "research gap", "methodological weakness",
                   "experimental validity", "results interpretation", "discussion", "citations", "writing quality", "missing evidence"]
CRITERIA = ("originality", "significance", "objectives", "literature_review", "gap_justification", "methodology", "experimental_validity",
            "results_interpretation", "discussion", "citations", "writing")


class Comment(BaseModel):
    severity: Literal["major", "minor"]
    category: Category
    section: SectionKey = Field(description="The section that most needs the change")
    comment: str
    recommendation: str
    needs_researcher: bool = Field(description="True if only new data, experiments or missing facts can resolve it")


Scores = create_model("Scores", **{c: (int, Field(ge=1, le=5, description="1 poor to 5 excellent")) for c in CRITERIA})


class PeerReview(BaseModel):
    scores: Scores
    comments: list[Comment]
    assessment: str = Field(description="Overall assessment in one or two paragraphs")
    recommendation: Literal["accept", "minor revision", "major revision", "reject"]


class AcademicReviewer(BaseAgent):
    name, stage, role = "Academic Peer Review Agent", "peer_review", REVIEWER

    def execute(self, ctx: AgentContext) -> AgentResult:
        with session_scope() as session:
            numbers = {p.id: p.number for p in rows(session, Paper, ctx.project_id)}
            references = "# Reference check\n" + "\n".join(
                f"[@P{numbers[r.paper_id]}]: {r.status.replace('_', ' ')}" + (f" ({'; '.join(r.issues)})" if r.issues else "")
                for r in rows(session, Reference, ctx.project_id, Reference.cited.is_(True)))
            history = rows(session, ReviewerComment, ctx.project_id, ReviewerComment.source == "reviewer")
            round_ = max((c.round for c in history), default=0) + 1
            context = k.join(k.brief(session, ctx.project_id), k.manuscript(session, ctx.project_id), k.results(session, ctx.project_id), references)
            earlier = "\n".join(f"- ({c.severity}, {c.section_key}, {c.status}) {c.comment} Response: {c.response or 'none'}"
                                for c in history if c.round == round_ - 1)
        prompt = f"Review the manuscript. This is review round {round_}."
        if earlier:
            prompt += ("\n\nComments from the previous round are below. Check whether each response really solved the problem. Repeat a comment only "
                       f"if it is still a problem and the authors could fix it with the material they have.\n{earlier}")
        answer = self.ask(ctx, prompt, PeerReview, context)
        with session_scope() as session:
            for old in rows(session, ReviewerComment, ctx.project_id, ReviewerComment.status == "open"):
                old.status = "superseded"
            for c in answer.comments:
                session.add(ReviewerComment(
                    project_id=ctx.project_id, round=round_, severity=c.severity, category=c.category, section_key=c.section,
                    comment=c.comment, recommendation=c.recommendation, status="unresolved" if c.needs_researcher else "open",
                    response="This needs new data or information from the researcher." if c.needs_researcher else ""))
            session.add(ReviewSummary(project_id=ctx.project_id, round=round_, recommendation=answer.recommendation,
                                      assessment=answer.assessment, scores=answer.scores.model_dump()))
        major = [c for c in answer.comments if c.severity == "major"]
        actionable = sum(not c.needs_researcher for c in answer.comments)
        return AgentResult(f"Review round {round_}: {answer.recommendation}, {len(major)} major and {len(answer.comments) - len(major)} minor comments.",
                           [f"Major comment: {c.comment}" for c in major[:3]], {"open_comments": actionable, "recommendation": answer.recommendation})
