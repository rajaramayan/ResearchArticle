"""Agent 3: Literature Review."""
from __future__ import annotations

from pydantic import BaseModel, Field

from agents import knowledge as k
from agents.base import AgentContext, AgentResult, BaseAgent
from database.models import LiteratureReview
from database.schema import session_scope
from prompts.agent_prompts import REVIEW
from services.manuscript import cited_numbers, word_count


class Review(BaseModel):
    content: str = Field(min_length=200, description="Thematic review in Markdown with ### theme headings, about 1200 to 2000 words")
    trends: list[str]
    contradictions: list[str] = Field(description="Disagreements between studies, with citations; empty if none are visible")


class LiteratureReviewer(BaseAgent):
    name, stage, role = "Literature Review Agent", "review", REVIEW

    def execute(self, ctx: AgentContext) -> AgentResult:
        with session_scope() as session:
            papers = k.selected_papers(session, ctx.project_id)
            if not papers:
                return AgentResult("No review was written because no relevant papers are available.", signals={"cited": 0})
            topic = " ".join(p.theme for p in papers[:20])
            context = k.join(k.brief(session, ctx.project_id), k.plan(session, ctx.project_id), k.papers(session, ctx.project_id),
                             k.passages(session, ctx.project_id, topic))
        prompt = "Write the literature review."
        if ctx.options.get("reason"):
            prompt += f" {ctx.options['reason']}"
        needed = min(5, len(papers))

        def enough(r: Review) -> list[str]:
            count = len(cited_numbers(r.content))
            return [] if count >= needed else [f"only {count} papers are cited; use at least {needed}"]

        answer = self.ask_cited(ctx, prompt, Review, lambda r: " ".join([r.content, *r.trends, *r.contradictions]), context, extra_check=enough)
        with session_scope() as session:
            session.add(LiteratureReview(project_id=ctx.project_id, **answer.model_dump()))
        cited = len(cited_numbers(answer.content))
        return AgentResult(f"Literature review of about {word_count(answer.content)} words citing {cited} papers.",
                           [f"Trend: {t}" for t in answer.trends[:3]], {"cited": cited})
