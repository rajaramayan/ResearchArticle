"""Shared agent runtime: context, retries, events, execution records and citation checks."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from pydantic import BaseModel
from sqlalchemy import func, select

from config import get_settings
from database.models import AgentExecution, ApiUsage, Paper, Project, utcnow
from database.schema import session_scope
from monitoring.event_logger import log_event
from orchestration.stages import next_title
from prompts.agent_prompts import system_prompt
from services.anthropic_service import LLM
from services.errors import InvalidModelOutput, JobCancelled, ResearchAgentError, WorkerStopping
from services.manuscript import cited_numbers, stray_citations
from services.security import redact

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


@dataclass
class AgentContext:
    project_id: str
    llm: LLM
    run_id: str = "manual"
    visit: str = "0"  # identifies one execution of one node, so a repeat after a crash is recognised
    feedback: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    check: Callable[[], None] = lambda: None  # raises when the job is cancelled or the worker stops
    sleep: Callable[[float], None] = time.sleep


@dataclass
class AgentResult:
    summary: str
    findings: list[str] = field(default_factory=list)
    signals: dict[str, Any] = field(default_factory=dict)


class BaseAgent:
    name = ""
    stage = ""
    role = ""

    def execute(self, ctx: AgentContext) -> AgentResult:
        raise NotImplementedError

    # ------------------------------------------------------------ helpers for subclasses
    def ask(self, ctx: AgentContext, prompt: str, schema: type[T], context: str = "", role: str | None = None,
            use_cache: bool = True) -> T:
        ctx.check()
        with session_scope() as session:
            language = session.get(Project, ctx.project_id).language
        if ctx.feedback:
            prompt += f"\n\nThe researcher asked for these changes to the previous version:\n{ctx.feedback}"
        return ctx.llm.structured(project_id=ctx.project_id, agent=self.name, schema=schema, context=context,
                                  system=system_prompt(role or self.role, language), prompt=prompt, use_cache=use_cache)

    def ask_cited(self, ctx: AgentContext, prompt: str, schema: type[T], text_of: Callable[[T], str], context: str = "",
                  role: str | None = None, extra_check: Callable[[T], list[str]] | None = None) -> T:
        """Ask for text with citations and send it back for correction when a citation is not a stored paper."""
        with session_scope() as session:
            valid = set(session.scalars(select(Paper.number).where(Paper.project_id == ctx.project_id)))
        request, problems = prompt, []
        for _ in range(3):
            answer = self.ask(ctx, request, schema, context, role)
            text = text_of(answer)
            problems = [f"[@P{n}] is not in the paper list" for n in cited_numbers(text) if n not in valid]
            problems += [f"'{c}' must use a [@P…] token or be removed" for c in stray_citations(text)]
            soft = extra_check(answer) if extra_check else []
            if not problems and not soft:
                return answer
            request = (f"{prompt}\n\nYour previous answer had these problems:\n- " + "\n- ".join(problems + soft)
                       + f"\n\nPrevious answer:\n{answer.model_dump_json()}\n\nReturn a corrected complete answer.")
        if problems:
            raise InvalidModelOutput("Citations could not be corrected: " + "; ".join(problems[:5]))
        return answer  # remaining soft problems are reported by the final integrity check

    def progress(self, ctx: AgentContext, message: str) -> None:
        with session_scope() as session:
            log_event(session, ctx.project_id, "AGENT_PROGRESS", message, agent=self.name, status="running")

    # ------------------------------------------------------------ runtime
    def run(self, ctx: AgentContext) -> AgentResult:
        settings = get_settings()
        for attempt in range(1, settings.agent_max_attempts + 1):
            ctx.check()
            started = time.monotonic()
            with session_scope() as session:
                execution = AgentExecution(project_id=ctx.project_id, run_id=ctx.run_id, agent=self.name, attempt=attempt)
                session.add(execution)
                session.flush()
                execution_id = execution.id
                usage_mark = session.scalar(select(func.max(ApiUsage.id))) or 0
                log_event(session, ctx.project_id, "AGENT_STARTED", f"{self.name} started.", agent=self.name,
                          status="running", retry_count=attempt - 1)
            try:
                result = self.execute(ctx)
                if not result.summary:
                    raise InvalidModelOutput("The agent returned no summary.")
            except (JobCancelled, WorkerStopping):
                self._close(ctx, execution_id, started, usage_mark, "interrupted")
                raise
            except Exception as exc:
                recoverable = isinstance(exc, ResearchAgentError) and exc.recoverable
                category = exc.category if isinstance(exc, ResearchAgentError) else "internal"
                if not isinstance(exc, ResearchAgentError):
                    log.exception("%s failed", self.name)
                delay = min(settings.agent_retry_base_seconds * 2 ** (attempt - 1), 120)
                final = not recoverable or attempt == settings.agent_max_attempts
                recovery = ("The workflow stopped. Fix the cause, then press Continue; finished stages are kept."
                            if final else f"Automatic retry in {delay:.0f} seconds.")
                self._close(ctx, execution_id, started, usage_mark, "failed", error=redact(str(exc)))
                with session_scope() as session:
                    log_event(session, ctx.project_id, "AGENT_FAILED", str(exc), agent=self.name, status="failed",
                              retry_count=attempt - 1, error={
                                  "category": category, "description": str(exc) or type(exc).__name__,
                                  "recovery": recovery, "fatal": final})
                if final:
                    raise
                self._wait(ctx, delay)
                with session_scope() as session:
                    log_event(session, ctx.project_id, "RETRY_STARTED", f"Attempt {attempt + 1} of {settings.agent_max_attempts}.",
                              agent=self.name, status="running", retry_count=attempt)
                continue
            duration, tokens = self._close(ctx, execution_id, started, usage_mark, "completed", summary=result.summary)
            with session_scope() as session:
                log_event(session, ctx.project_id, "AGENT_COMPLETED", result.summary, agent=self.name, status="completed",
                          duration=duration, tokens=tokens, retry_count=attempt - 1,
                          data={"findings": result.findings[:5], "next_stage": next_title(self.stage) if self.stage else None},
                          dedupe_key=None if ctx.run_id == "manual" else f"done:{ctx.run_id}:{self.stage}:{ctx.visit}")
            return result
        raise AssertionError("unreachable")

    def _close(self, ctx: AgentContext, execution_id: int, started: float, usage_mark: int, status: str,
               summary: str = "", error: str = "") -> tuple[float, int]:
        duration = time.monotonic() - started
        with session_scope() as session:
            tokens = session.scalar(select(func.sum(
                ApiUsage.input_tokens + ApiUsage.output_tokens + ApiUsage.cache_read_tokens + ApiUsage.cache_write_tokens))
                .where(ApiUsage.project_id == ctx.project_id, ApiUsage.agent == self.name, ApiUsage.id > usage_mark)) or 0
            execution = session.get(AgentExecution, execution_id)
            if execution:
                execution.status, execution.summary, execution.error = status, summary, error
                execution.duration_seconds, execution.tokens, execution.finished_at = duration, tokens, utcnow()
        return duration, tokens

    @staticmethod
    def _wait(ctx: AgentContext, seconds: float) -> None:
        while seconds > 0:
            ctx.check()
            ctx.sleep(min(seconds, 2))
            seconds -= 2
