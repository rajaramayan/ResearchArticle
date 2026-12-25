"""Agent 11: Academic Humanization and Language Refinement."""
from __future__ import annotations

from pydantic import BaseModel, Field

from agents import knowledge as k
from agents.base import AgentContext, AgentResult, BaseAgent
from agents.paper_writer import save_section
from database.models import RevisionRecord
from database.schema import session_scope
from monitoring.event_logger import log_event
from prompts.agent_prompts import HUMANIZER
from services.database_service import rows
from services.manuscript import REFINABLE, TITLES, preservation_problems


class Refined(BaseModel):
    content: str = Field(min_length=1)


class HumanizationAgent(BaseAgent):
    name, stage, role = "Academic Humanization Agent", "humanization", HUMANIZER

    def execute(self, ctx: AgentContext) -> AgentResult:
        with session_scope() as session:
            sections = k.section_texts(session, ctx.project_id)
            done = {(r.section_key, text) for r in rows(session, RevisionRecord, ctx.project_id, RevisionRecord.kind == "humanization")
                    for text in ([r.revised] if r.status != "rejected" else [r.original])}
            todo = {key: sections[key].content for key in REFINABLE if key in sections and sections[key].content
                    and not sections[key].approved and (key, sections[key].content) not in done
                    and not sections[key].content.startswith("[MISSING:")}
        refined, kept = 0, []
        for key, original in todo.items():
            text = self._refine(ctx, key, original)
            if text is None:
                kept.append(TITLES[key])
                continue
            with session_scope() as session:
                save_section(session, ctx.project_id, key, text, "humanization")
            refined += 1
        with session_scope() as session:
            log_event(session, ctx.project_id, "HUMANIZATION_COMPLETED", f"{refined} sections refined.", agent=self.name, status="completed")
        summary = f"Language refined in {refined} sections; numbers, citations, equations and tables are unchanged."
        if kept:
            summary += f" Original text kept for {', '.join(kept)} because a refinement changed protected content."
        return AgentResult(summary)

    def _refine(self, ctx: AgentContext, key: str, original: str) -> str | None:
        prompt = f"Refine the language of the section '{TITLES[key]}'.\n\n{original}"
        request = prompt
        for _ in range(2):
            text = self.ask(ctx, request, Refined).content.strip()
            problems = preservation_problems(original, text)
            if not problems:
                return text
            request = prompt + "\n\nYour previous version changed protected content: " + "; ".join(problems) + ". Keep it exactly as in the original."
        return None
