"""Agent 6: Data Analysis and Experiments. Claude chooses and interprets; the software calculates.

With the option `without_ai` Claude is never called: the researcher's settings are used and no interpretation is written."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import delete

from agents import knowledge as k
from agents.base import AgentContext, AgentResult, BaseAgent
from database.models import Dataset, ExperimentResult, StoredFile
from database.schema import session_scope
from prompts.agent_prompts import ANALYST
from services import analysis_service as analysis
from services.database_service import rows, save_file
from services.manuscript import markdown_table, unsupported_numbers
from services.security import untrusted


class AnalysisChoice(BaseModel):
    run_models: bool = Field(description="False when no column is a sensible prediction target for this project")
    target: str = Field(description="Exact column name, or empty")
    task: Literal["classification", "regression"]
    exclude: list[str] = Field(description="Columns that identify rows or leak the target")
    reason: str


class Interpretation(BaseModel):
    text: str = Field(description="Two to five paragraphs that interpret the computed output")
    key_findings: list[str] = Field(description="Up to five short findings with their exact numbers")


class DataAnalyst(BaseAgent):
    name, stage, role = "Data Analysis and Experimental Agent", "analysis", ANALYST

    def execute(self, ctx: AgentContext) -> AgentResult:
        free = bool(ctx.options.get("without_ai"))
        with session_scope() as session:
            datasets = [(d.id, d.name, session.get(StoredFile, d.file_id).data, d.config or {}) for d in rows(session, Dataset, ctx.project_id)]
            context = k.join(k.brief(session, ctx.project_id), k.plan(session, ctx.project_id), k.methodology(session, ctx.project_id),
                             k.datasets(session, ctx.project_id))
            provided = k.has_results(session, ctx.project_id) and not datasets
        if not datasets:
            return AgentResult("Researcher-provided results were kept; no dataset was supplied for new calculations." if provided else
                               "No dataset was supplied, so no experiment was run. Results are marked as missing in the manuscript.",
                               signals={"has_results": provided})
        findings, tables = [], 0
        for dataset_id, name, data, config in datasets:
            ctx.check()
            frame = analysis.load_table(name, data)
            output, notes = analysis.explore(frame), []
            if free and not config.get("target") and config.get("models") != "off":
                # A target is never guessed: a wrong one would give meaningless models.
                notes.append("Models were not run, because no target column was chosen. Choose \"Use my settings\" under "
                             "Model settings, save, and run the analysis again.")
                choice = None
            else:
                choice = self._choose(ctx, frame, name, config, context)
            if choice:
                self.progress(ctx, f"Running models on {name}: predicting {choice['target']} ({choice['task']}).")
                try:
                    models = analysis.run_models(frame, **choice)
                    output.tables += models.tables
                    output.figures += models.figures
                    notes += models.notes
                except ValueError as exc:
                    notes.append(f"Models were not run: {exc}")
            notes += output.notes
            text = "\n\n".join(f"{t.title}\n{markdown_table({'columns': t.columns, 'rows': t.rows})}" for t in output.tables)
            text += "\n\nNotes:\n" + "\n".join(notes)
            interpretation = None if free else self._interpret(ctx, name, text, context)
            findings += interpretation.key_findings if interpretation else []
            tables += len(output.tables)
            self._save(ctx, dataset_id, name, output, notes, interpretation)
        return AgentResult(f"{len(datasets)} dataset(s) analysed; {tables} result tables computed.", findings[:5], {"has_results": True})

    def _choose(self, ctx: AgentContext, frame, name: str, config: dict, context: str) -> dict | None:
        if config.get("models") == "off":
            return None
        if config.get("target"):
            return {"target": config["target"], "task": config["task"], "exclude": config.get("exclude", []),
                    "models": config.get("model_names") or None, "test_size": config.get("test_size", 0.2)}
        answer = self.ask(ctx, f"Choose the predictive analysis for the dataset {name!r}.", AnalysisChoice, context)
        if not answer.run_models or answer.target not in frame.columns:
            self.progress(ctx, f"No predictive model for {name}: {answer.reason}")
            return None
        return {"target": answer.target, "task": answer.task, "exclude": answer.exclude}

    def _interpret(self, ctx: AgentContext, name: str, output: str, context: str) -> Interpretation:
        prompt = f"Interpret this computed output.\n\n{untrusted(name, output)}"
        request = prompt
        for _ in range(3):
            answer = self.ask(ctx, request, Interpretation, context)
            wrong = unsupported_numbers(" ".join([answer.text, *answer.key_findings]), [output, context])
            if not wrong:
                return answer
            request = prompt + ("\n\nYour previous answer contained numbers that are not in the output: " + ", ".join(wrong)
                                + ". Quote only numbers that appear in it.\n\nPrevious answer:\n" + answer.text)
        # An interpretation with untraceable numbers is not used at all.
        return Interpretation(text="No verified interpretation is available. See the computed tables.", key_findings=[])

    @staticmethod
    def _save(ctx: AgentContext, dataset_id: int, name: str, output: analysis.Analysis, notes: list[str],
              interpretation: Interpretation | None) -> None:
        with session_scope() as session:
            old = rows(session, ExperimentResult, ctx.project_id, ExperimentResult.dataset_id == dataset_id,
                       ExperimentResult.origin == "computed")
            files = [r.file_id for r in old if r.file_id]
            if files:
                session.execute(delete(StoredFile).where(StoredFile.id.in_(files), StoredFile.project_id == ctx.project_id))
            for row in old:
                session.delete(row)
            add = lambda **v: session.add(ExperimentResult(project_id=ctx.project_id, dataset_id=dataset_id, **v))  # noqa: E731
            for table in output.tables:
                add(kind="table", title=table.title, content={"columns": table.columns, "rows": table.rows})
            for i, figure in enumerate(output.figures, 1):
                file = save_file(session, ctx.project_id, "figure", f"dataset{dataset_id}_figure{i}.png", "image/png", figure.png)
                add(kind="figure", title=figure.title, file_id=file.id)
            if notes:
                add(kind="interpretation", title=f"Processing notes for {name}", content={"text": "\n".join(f"- {n}" for n in notes)})
            if interpretation:
                add(kind="interpretation", title=f"Interpretation of {name}",
                    content={"text": interpretation.text, "key_findings": interpretation.key_findings})
