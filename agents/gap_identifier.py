"""Agent 4: Research Gap Identification."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import delete

from agents import knowledge as k
from agents.base import AgentContext, AgentResult, BaseAgent
from database.models import ResearchGap
from database.schema import session_scope
from prompts.agent_prompts import GAPS


class Gap(BaseModel):
    kind: Literal["methodological", "theoretical", "empirical", "technological"]
    description: str
    evidence: str = Field(description="What the supporting papers say or omit")
    paper_numbers: list[int] = Field(description="Numbers of supporting papers, for example [3, 7]; empty if unsupported")
    significance: str
    contribution: str = Field(description="How this project could address the gap")


class Gaps(BaseModel):
    gaps: list[Gap] = Field(min_length=1, description="Three to six gaps, most important first")


class GapIdentifier(BaseAgent):
    name, stage, role = "Research Gap Identification Agent", "gaps", GAPS

    def execute(self, ctx: AgentContext) -> AgentResult:
        with session_scope() as session:
            valid = {p.number for p in k.selected_papers(session, ctx.project_id)}
            context = k.join(k.brief(session, ctx.project_id), k.plan(session, ctx.project_id), k.papers(session, ctx.project_id),
                             k.review(session, ctx.project_id), k.gaps(session, ctx.project_id) if ctx.feedback else "")
        answer = self.ask_cited(ctx, "Identify the research gaps.", Gaps, lambda a: " ".join(g.description + g.evidence for g in a.gaps), context)
        supported = 0
        with session_scope() as session:
            session.execute(delete(ResearchGap).where(ResearchGap.project_id == ctx.project_id))
            for gap in answer.gaps:
                numbers = [n for n in dict.fromkeys(gap.paper_numbers) if n in valid]  # evidence must exist
                supported += bool(numbers)
                session.add(ResearchGap(project_id=ctx.project_id, **gap.model_dump(exclude={"paper_numbers"}), paper_numbers=numbers,
                                        status="supported" if numbers else "hypothesis"))
        return AgentResult(f"{len(answer.gaps)} research gaps: {supported} supported by retrieved papers, "
                           f"{len(answer.gaps) - supported} marked as hypotheses.",
                           [f"Gap: {g.description}" for g in answer.gaps[:3]], {"supported": supported})
