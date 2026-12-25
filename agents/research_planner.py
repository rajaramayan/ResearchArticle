"""Agent 1: Research Planning."""
from __future__ import annotations

from pydantic import BaseModel, Field
from sqlalchemy import delete

from agents import knowledge as k
from agents.base import AgentContext, AgentResult, BaseAgent
from database.models import ResearchObjective, ResearchPlan
from database.schema import session_scope
from prompts.agent_prompts import PLANNER


class ProposalPart(BaseModel):
    heading: str
    content: str


class Plan(BaseModel):
    domain: str
    problem: str = Field(min_length=20, description="Two to four sentences")
    significance: str
    objectives: list[str] = Field(min_length=1, description="Three to five")
    questions: list[str] = Field(min_length=1, description="One for each main objective")
    hypotheses: list[str]
    contributions: list[str]
    keywords: list[str] = Field(description="Four to eight search-friendly keywords")
    proposal: list[ProposalPart] = Field(description="Structure of the research proposal with a short text for each part")


class ResearchPlanner(BaseAgent):
    name, stage, role = "Research Planning Agent", "planning", PLANNER

    def execute(self, ctx: AgentContext) -> AgentResult:
        with session_scope() as session:
            context = k.brief(session, ctx.project_id)
            if ctx.feedback:
                context = k.join(context, "# Previous version\n" + k.plan(session, ctx.project_id))
        plan = self.ask(ctx, "Prepare the research plan.", Plan, context)
        save_plan(ctx.project_id, plan)
        return AgentResult(f"Research plan with {len(plan.objectives)} objectives, {len(plan.questions)} research questions "
                           f"and {len(plan.hypotheses)} hypotheses.", [f"Research problem: {plan.problem}"])


def save_plan(project_id: str, plan: Plan) -> None:
    with session_scope() as session:
        session.add(ResearchPlan(project_id=project_id, problem=plan.problem, significance=plan.significance, domain=plan.domain,
                                 contributions=plan.contributions, keywords=plan.keywords,
                                 proposal=[p.model_dump() for p in plan.proposal]))
        save_objectives(session, project_id, plan.objectives, plan.questions, plan.hypotheses)


def save_objectives(session, project_id: str, objectives: list[str], questions: list[str], hypotheses: list[str]) -> None:
    session.execute(delete(ResearchObjective).where(ResearchObjective.project_id == project_id))
    for kind, items in (("objective", objectives), ("question", questions), ("hypothesis", hypotheses)):
        session.add_all(ResearchObjective(project_id=project_id, kind=kind, text=t.strip(), position=i)
                        for i, t in enumerate(items) if t.strip())
