"""Agent 7: Academic Research Paper Writing (outline, sections, abstract)."""
from __future__ import annotations

from pydantic import BaseModel, Field, create_model

from agents import knowledge as k
from agents.base import AgentContext, AgentResult, BaseAgent
from database.models import ManuscriptSection, ResearchObjective, RevisionRecord
from database.schema import session_scope
from prompts.agent_prompts import WRITER
from services.database_service import rows
from services.errors import FatalError
from services.manuscript import DERIVED, FRONT, SECTIONS, TITLES, TOKEN, WRITTEN, unsupported_numbers, word_count

NO_RESULTS = ("[MISSING: experimental results. No dataset or researcher-provided results are available, "
              "so no findings can be reported.]")
GUIDANCE = {
    "introduction": "Context, problem, why it matters, aim and structure of the paper. 500 to 800 words.",
    "background": "Concepts, theory and definitions a reader needs. 400 to 700 words.",
    "literature_review": "Adapt the literature review to the manuscript: thematic, critical and cited. 900 to 1500 words.",
    "research_gap": "The gaps this study addresses. Present unsupported gaps openly as hypotheses. 200 to 400 words.",
    "methodology": "The design in enough detail to reproduce. Use future or conditional wording for steps not yet carried out. 600 to 1100 words.",
    "experimental_setup": "Data, preprocessing, models, settings and evaluation actually used, taken from the completed results. If nothing was run, describe the planned setup as planned. 250 to 500 words.",
    "results": "Report the completed results objectively and place their table and figure markers. Leave interpretation to the discussion. 300 to 700 words.",
    "discussion": "Interpret the results against the research questions, hypotheses and literature. Without results, discuss only what the study could show, and say clearly that nothing has been tested. 500 to 900 words.",
    "limitations": "Honest limits of the data, methods, literature search and conclusions. 150 to 350 words.",
    "future_work": "Concrete next steps that follow from the limits and gaps. 150 to 300 words.",
    "conclusion": "What was done, what was found and what it means, without new claims or citations. 150 to 300 words.",
}


class SectionOutline(BaseModel):
    points: list[str]


Outline = create_model("Outline", title=(str, Field(description="Specific, accurate working title")),
                       **{key: (SectionOutline, ...) for key in WRITTEN})


class SectionText(BaseModel):
    content: str = Field(min_length=20)


class FrontMatter(BaseModel):
    title: str = Field(max_length=300)
    abstract: str = Field(description="150 to 250 words, no citations: background, aim, method, results, conclusion")
    keywords: list[str] = Field(description="Four to seven")


def ensure_sections(session, project_id: str) -> dict[str, ManuscriptSection]:
    existing = {s.key: s for s in rows(session, ManuscriptSection, project_id)}
    for position, (key, title) in enumerate(SECTIONS):
        if key not in existing:
            existing[key] = ManuscriptSection(project_id=project_id, key=key, title=title, position=position)
            session.add(existing[key])
    session.flush()
    return existing


def fill_derived(session, project_id: str) -> None:
    """Objectives, questions and hypotheses come word for word from the approved plan."""
    sections = ensure_sections(session, project_id)
    items = rows(session, ResearchObjective, project_id, order=ResearchObjective.position)
    for key, kind in (("objectives", "objective"), ("questions", "question"), ("hypotheses", "hypothesis")):
        sections[key].content = "\n".join(f"{i}. {o.text}" for i, o in enumerate([o for o in items if o.kind == kind], 1))


def save_section(session, project_id: str, key: str, content: str, kind: str, note: str = "") -> None:
    """Change a section and keep the previous text in the history."""
    section = ensure_sections(session, project_id)[key]
    content = content.strip()
    if section.content == content:
        return
    session.add(RevisionRecord(project_id=project_id, kind=kind, section_key=key, original=section.content, revised=content, note=note))
    section.content = content


def writing_context(session, project_id: str) -> str:
    return k.join(k.brief(session, project_id), k.plan(session, project_id), k.papers(session, project_id), k.review(session, project_id),
                  k.gaps(session, project_id), k.methodology(session, project_id), k.results(session, project_id))


class OutlineWriter(BaseAgent):
    name, stage, role = "Academic Research Paper Writing Agent", "outline", WRITER

    def execute(self, ctx: AgentContext) -> AgentResult:
        with session_scope() as session:
            context = writing_context(session, ctx.project_id)
        answer = self.ask(ctx, "Plan the manuscript: a working title and three to six key points for each section.", Outline, context).model_dump()
        with session_scope() as session:
            sections = ensure_sections(session, ctx.project_id)
            if not sections["title"].approved:
                sections["title"].content = answer["title"]
            for key in WRITTEN:
                sections[key].outline = "\n".join(f"- {p}" for p in answer[key]["points"])
            fill_derived(session, ctx.project_id)
        return AgentResult(f"Outline for {len(WRITTEN)} manuscript sections: {answer['title']}")


class PaperWriter(BaseAgent):
    name, stage, role = "Academic Research Paper Writing Agent", "writing", WRITER

    def execute(self, ctx: AgentContext) -> AgentResult:
        only = ctx.options.get("section")
        with session_scope() as session:
            sections = ensure_sections(session, ctx.project_id)
            fill_derived(session, ctx.project_id)
            locked = {key for key, s in sections.items() if s.approved}
            context = writing_context(session, ctx.project_id)
        if only:
            if only in DERIVED:
                raise FatalError(f"{TITLES[only]} is built from approved records and cannot be generated here.")
            if only in locked:
                raise FatalError(f"{TITLES[only]} is approved and locked. Remove the approval to regenerate it.")
        keys = [only] if only else [key for key in WRITTEN if key not in locked]
        for key in keys:
            if key not in FRONT:
                self._write(ctx, key, context)
                self.progress(ctx, f"{TITLES[key]} written.")
        if only is None or only in FRONT:
            self._front(ctx, {only} if only else FRONT - locked)
        with session_scope() as session:
            words = sum(word_count(s.content) for s in ensure_sections(session, ctx.project_id).values())
        done = TITLES[only] + " generated" if only else f"{len(keys)} sections written"
        return AgentResult(f"{done}; the manuscript has about {words} words.")

    def _write(self, ctx: AgentContext, key: str, context: str) -> None:
        with session_scope() as session:
            sections = ensure_sections(session, ctx.project_id)
            if key == "results" and not k.has_results(session, ctx.project_id):
                save_section(session, ctx.project_id, key, NO_RESULTS, "draft")
                return
            outline = sections[key].outline
            earlier = [s for s, _ in SECTIONS[:[x for x, _ in SECTIONS].index(key)] if s in WRITTEN]
            previous = "\n\n".join(f"## {TITLES[s]}\n{sections[s].content}" for s in earlier if sections[s].content)
            used = sorted({t.group() for s, record in sections.items() if s != key for t in TOKEN.finditer(record.content)})
            passages = k.passages(session, ctx.project_id, f"{TITLES[key]} {outline}")
            evidence = k.evidence(session, ctx.project_id)
        prompt = k.join(f"Write the section '{TITLES[key]}'. {GUIDANCE[key]}", f"Approved outline:\n{outline}" if outline else "",
                        f"Markers already placed elsewhere, do not repeat them: {', '.join(used)}" if used else "", passages,
                        f"# Sections already written\n{previous}" if previous else "")

        def sourced(answer: SectionText) -> list[str]:
            wrong = unsupported_numbers(answer.content, evidence)
            return [f"these numbers are not in the material: {', '.join(wrong)}"] if wrong else []

        answer = self.ask_cited(ctx, prompt, SectionText, lambda a: a.content, context, extra_check=sourced)
        with session_scope() as session:
            save_section(session, ctx.project_id, key, answer.content, "draft")

    def _front(self, ctx: AgentContext, keys: set[str]) -> None:
        with session_scope() as session:
            manuscript, evidence = k.manuscript(session, ctx.project_id, skip="abstract"), k.evidence(session, ctx.project_id)

        def sourced(a: FrontMatter) -> list[str]:
            wrong = unsupported_numbers(a.abstract, evidence)
            return [f"these numbers are not in the material: {', '.join(wrong)}"] if wrong else []

        answer = self.ask_cited(ctx, "Write the title, abstract and keywords for this manuscript. If there are no results, the abstract must say "
                                "that the study is proposed.", FrontMatter, lambda a: a.abstract, manuscript, extra_check=sourced)
        values = {"title": answer.title, "abstract": answer.abstract, "keywords": ", ".join(answer.keywords)}
        with session_scope() as session:
            for key in keys:
                save_section(session, ctx.project_id, key, values[key], "draft")
