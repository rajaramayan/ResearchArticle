"""Agent 2: Academic Literature Research."""
from __future__ import annotations

from pydantic import BaseModel, Field
from sqlalchemy import delete, select

from agents import knowledge as k
from agents.base import AgentContext, AgentResult, BaseAgent
from config import get_settings
from database.models import DocumentChunk, LiteratureFinding, Paper, ResearchPlan
from database.schema import session_scope
from prompts.agent_prompts import LITERATURE
from services import arxiv_service, literature_search
from services.database_service import latest, rows, save_file
from services.errors import ResearchAgentError
from services.pdf_service import extract_pages, index_paper
from services.security import untrusted

BATCH = 10
MIN_RELEVANCE = 50


class Queries(BaseModel):
    queries: list[str] = Field(min_length=1, description="Three or four short keyword queries of three to seven words, without operators")


class Assessment(BaseModel):
    number: int = Field(description="The paper number, for example 12 for P12")
    relevance: int = Field(ge=0, le=100, description="How useful the paper is for this project")
    theme: str = Field(description="Short research theme, shared between related papers")
    summary: str
    methods: str
    findings: str
    limitations: str


class Assessments(BaseModel):
    papers: list[Assessment]


class LiteratureResearcher(BaseAgent):
    name, stage, role = "Academic Literature Research Agent", "literature", LITERATURE

    def execute(self, ctx: AgentContext) -> AgentResult:
        settings, round_ = get_settings(), int(ctx.options.get("round", 1))
        with session_scope() as session:
            context = k.join(k.brief(session, ctx.project_id), k.plan(session, ctx.project_id))
            plan = latest(session, ResearchPlan, ctx.project_id)
            topic = f"{plan.problem} {' '.join(plan.keywords)}" if plan else context
        prompt = "Write search queries for academic databases that cover the main themes of this project."
        if round_ > 1:
            prompt += f" Search round {round_}: earlier queries found too few relevant papers, so use broader terms and synonyms."
        queries = self.ask(ctx, prompt, Queries, context).queries[:4]
        self.progress(ctx, "Searching with: " + "; ".join(queries))
        records, status = literature_search.search_all(queries)
        self.progress(ctx, "Search results: " + "; ".join(f"{s}: {t}" for s, t in status.items()))
        candidates = literature_search.prefilter(records, topic, int(settings.max_papers * 1.5))

        with session_scope() as session:
            literature_search.store(session, ctx.project_id, candidates)
            assessed = set(session.scalars(select(LiteratureFinding.paper_id).where(LiteratureFinding.project_id == ctx.project_id)))
            todo = [p for p in rows(session, Paper, ctx.project_id, order=Paper.number) if p.id not in assessed or ctx.feedback]
            entries = []
            for p in todo:
                text = p.abstract
                if p.file_id:
                    chunks = session.scalars(select(DocumentChunk.text).where(DocumentChunk.paper_id == p.id)
                                             .order_by(DocumentChunk.position)).all()
                    text = "\n".join(chunks[:8] + chunks[8:][-4:])
                entries.append((p.number, untrusted(f"P{p.number}", f"Title: {p.title}\nYear: {p.year}\nText: {text[:14000]}"), bool(p.file_id)))
        for start in range(0, len(entries), BATCH):
            self._assess(ctx, entries[start:start + BATCH], context)
        return self._select(ctx, status)

    def _assess(self, ctx: AgentContext, batch: list[tuple[int, str, bool]], context: str) -> None:
        answer = self.ask(ctx, "Assess every paper below for this project.\n\n" + "\n\n".join(t for _, t, _ in batch), Assessments, context)
        full_text = {n: f for n, _, f in batch}
        with session_scope() as session:
            papers = {p.number: p for p in rows(session, Paper, ctx.project_id, Paper.number.in_(list(full_text)))}
            for a in answer.papers:
                paper = papers.get(a.number)
                if paper is None:
                    continue  # a number that was not in the batch
                paper.relevance, paper.theme = a.relevance, a.theme[:300]
                session.execute(delete(LiteratureFinding).where(LiteratureFinding.paper_id == paper.id))
                session.add(LiteratureFinding(project_id=ctx.project_id, paper_id=paper.id, summary=a.summary, methods=a.methods,
                                              findings=a.findings, limitations=a.limitations,
                                              basis="full_text" if full_text[a.number] else "abstract"))

    def _select(self, ctx: AgentContext, status: dict[str, str]) -> AgentResult:
        settings = get_settings()
        with session_scope() as session:
            papers = sorted(rows(session, Paper, ctx.project_id), key=lambda p: -(p.relevance or 0))
            chosen = 0
            for p in papers:
                if p.source == "Upload" or p.file_id:
                    p.selected = True  # the researcher's own papers are always kept
                else:
                    p.selected = (p.relevance or 0) >= MIN_RELEVANCE and chosen < settings.max_papers
                chosen += p.selected
            downloads = [(p.id, p.pdf_url) for p in papers if p.selected and not p.file_id
                         and p.pdf_url.startswith("https://arxiv.org/")][:settings.max_fulltext_downloads]
            findings = [f"{p.title} ({p.year})" for p in papers if p.selected][:3]
            total = len(papers)
        full_texts = 0
        for paper_id, url in downloads:
            ctx.check()
            try:
                data = arxiv_service.download_pdf(url)
                if not data:
                    continue
                pages = extract_pages(data)
                with session_scope() as session:
                    paper = session.get(Paper, paper_id)
                    paper.file_id = save_file(session, ctx.project_id, "paper", f"P{paper.number}.pdf", "application/pdf", data).id
                    index_paper(session, paper, pages)
                full_texts += 1
            except (ResearchAgentError, ValueError) as exc:
                self.progress(ctx, f"A full text could not be used: {exc}")
        failed = [s for s, t in status.items() if t.startswith("error")]
        summary = f"{chosen} relevant papers selected from {total} assessed; {full_texts} full texts added."
        if failed:
            summary += f" Incomplete sources: {', '.join(failed)}."
        return AgentResult(summary, [f"Key paper: {f}" for f in findings], {"relevant": chosen})
