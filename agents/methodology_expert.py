"""Agent 5: Research Methodology."""
from __future__ import annotations

from pydantic import BaseModel, Field

from agents import knowledge as k
from agents.base import AgentContext, AgentResult, BaseAgent
from database.models import Methodology
from database.schema import session_scope
from prompts.agent_prompts import METHODOLOGY


class Choice(BaseModel):
    name: str
    rationale: str


class MethodologyPlan(BaseModel):
    research_design: str
    dataset_requirements: list[str]
    data_collection: list[str]
    preprocessing: list[str]
    algorithms: list[Choice] = Field(description="Algorithms, models or analytical techniques; for qualitative work, the analysis approach")
    experimental_procedure: list[str]
    evaluation_metrics: list[str] = Field(description="Metrics, or quality criteria for qualitative work")
    statistical_tests: list[str]
    comparison_experiments: list[str]
    reproducibility: list[str]
    ethics: list[str]


REQUIRED = ("research_design", "dataset_requirements", "algorithms", "experimental_procedure", "evaluation_metrics", "reproducibility")


class MethodologyExpert(BaseAgent):
    name, stage, role = "Research Methodology Agent", "methodology", METHODOLOGY

    def execute(self, ctx: AgentContext) -> AgentResult:
        with session_scope() as session:
            context = k.join(k.brief(session, ctx.project_id), k.plan(session, ctx.project_id), k.gaps(session, ctx.project_id),
                             k.papers(session, ctx.project_id), k.datasets(session, ctx.project_id),
                             k.methodology(session, ctx.project_id) if ctx.feedback or ctx.options.get("missing") else "")
        prompt = "Design the research methodology. If a dataset is listed, design for that dataset."
        if ctx.options.get("missing"):
            prompt += f" The previous version was incomplete. Complete these parts: {', '.join(ctx.options['missing'])}."
        content = self.ask(ctx, prompt, MethodologyPlan, context).model_dump()
        with session_scope() as session:
            session.add(Methodology(project_id=ctx.project_id, content=content))
        missing = [key for key in REQUIRED if not content[key]]
        return AgentResult(f"Proposed methodology with {len(content['algorithms'])} analytical techniques and "
                           f"{len(content['evaluation_metrics'])} evaluation criteria.",
                           [f"Design: {content['research_design']}"], {"missing": missing})
