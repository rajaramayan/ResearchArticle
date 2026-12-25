"""The LangGraph workflow that coordinates all agents."""
from __future__ import annotations

from typing import Any, Callable

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from sqlalchemy import select, update

from agents.academic_reviewer import AcademicReviewer
from agents.base import AgentContext, AgentResult, BaseAgent
from agents.data_analyst import DataAnalyst
from agents.gap_identifier import GapIdentifier
from agents.humanization_agent import HumanizationAgent
from agents.integrity import IntegrityVerifier, manuscript_hash
from agents.literature_researcher import LiteratureResearcher
from agents.literature_review import LiteratureReviewer
from agents.methodology_expert import MethodologyExpert
from agents.paper_writer import OutlineWriter, PaperWriter
from agents.reference_verifier import ReferenceCorrector, ReferenceVerifier
from agents.research_planner import ResearchPlanner
from agents.revision_agent import RevisionAgent
from config import get_settings
from database.models import (
    ApprovalRequest, IntegrityReport, Project, ReviewerComment, ReviewSummary, WorkflowCheckpoint, WorkflowStage, utcnow,
)
from database.schema import session_scope
from monitoring.cost_monitor import usage_report
from monitoring.event_logger import log_event
from monitoring.progress_tracker import set_stage
from orchestration import approval_manager, routing
from orchestration.stages import BY_KEY, STAGES
from orchestration.state import ResearchState
from services import document_service
from services.anthropic_service import LLM
from services.database_service import latest, rows
from services.security import has_secret_key, sign_download

AGENTS: dict[str, type[BaseAgent]] = {
    "planning": ResearchPlanner, "literature": LiteratureResearcher, "review": LiteratureReviewer, "gaps": GapIdentifier,
    "methodology": MethodologyExpert, "analysis": DataAnalyst, "outline": OutlineWriter, "writing": PaperWriter,
    "verification": ReferenceVerifier, "correction": ReferenceCorrector, "peer_review": AcademicReviewer, "revision": RevisionAgent,
    "humanization": HumanizationAgent, "integrity": IntegrityVerifier,
}


class DocumentGenerator(BaseAgent):
    """Creates the final files through the same runtime, so it has retries, events and timing."""
    name, stage = "Document Generation Service", "export"

    def execute(self, ctx: AgentContext) -> AgentResult:
        with session_scope() as session:
            report = latest(session, IntegrityReport, ctx.project_id)
            if report is None or not report.passed:
                raise ValueError("The integrity check has not passed, so final documents cannot be created.")
            files = document_service.export(session, ctx.project_id)
            return AgentResult(f"Final documents created: {', '.join(f.name for f in files.values())}.",
                               signals={"files": {name: f.id for name, f in files.items()}})


class Workflow:
    def __init__(self, llm: LLM, checkpointer: BaseCheckpointSaver, check: Callable[[], None] = lambda: None,
                 sleep: Callable[[float], None] | None = None) -> None:
        self.llm, self.check, self.sleep = llm, check, sleep
        self.graph = self._build().compile(checkpointer=checkpointer)

    # ------------------------------------------------------------ graph
    def _build(self) -> StateGraph:
        graph = StateGraph(ResearchState)
        for key in AGENTS:
            graph.add_node(key, self._agent_node(key))
        for gate in [*routing.GATES, "integrity"]:
            graph.add_node(f"gate_{gate}", self._gate_node(gate))
        graph.add_node("export", self._export_node)

        graph.add_conditional_edges(START, lambda s: s["start_at"], {s.key: s.key for s in STAGES})
        graph.add_edge("planning", "gate_problem")
        graph.add_conditional_edges("literature", routing.after_literature, ["literature", "review"])
        graph.add_edge("review", "gaps")
        graph.add_conditional_edges("gaps", routing.after_gaps, ["review", "gate_gaps"])
        graph.add_conditional_edges("methodology", routing.after_methodology, ["methodology", "gate_methodology"])
        graph.add_edge("analysis", "gate_findings")
        graph.add_edge("outline", "gate_structure")
        graph.add_edge("writing", "verification")
        graph.add_conditional_edges("verification", routing.after_verification, ["correction", "peer_review", "humanization"])
        graph.add_edge("correction", "verification")
        graph.add_conditional_edges("peer_review", routing.after_review, ["revision", "humanization"])
        graph.add_edge("revision", "verification")
        graph.add_edge("humanization", "integrity")
        graph.add_conditional_edges("integrity", routing.after_integrity, ["gate_final", "gate_integrity", "correction", "revision"])
        for gate, (redo, proceed) in routing.GATES.items():
            if gate != "final":
                graph.add_conditional_edges(f"gate_{gate}", routing.after_gate(gate), [redo, proceed])
        graph.add_conditional_edges("gate_integrity", routing.after_integrity_gate, ["integrity", "revision"])
        graph.add_conditional_edges("gate_final", routing.after_final_gate, ["revision", "integrity", "export"])
        graph.add_edge("export", END)
        return graph

    def _agent_node(self, key: str):
        agent = AGENTS[key]()

        def node(state: ResearchState) -> dict[str, Any]:
            project_id, run_id = state["project_id"], state["run_id"]
            signals, counters = dict(state.get("signals") or {}), dict(state.get("counters") or {})
            limits, feedback = dict(state.get("limits") or {}), dict(state.get("feedback") or {})
            counters[key] = counters.get(key, 0) + 1
            limits[key] = limits.get(key, 0) + 1
            options: dict[str, Any] = {}
            if key == "literature":
                options["round"] = limits[key]
            if key == "methodology" and signals.get("missing"):
                options["missing"] = signals["missing"]
            if key == "review" and limits.get("gaps"):
                options["reason"] = "No research gap could be supported last time, so analyse the stated limitations of the studies in more depth."
            late = state.get("late", False) or key == "humanization"
            with session_scope() as session:
                if key == "humanization":
                    session.execute(update(WorkflowStage).where(
                        WorkflowStage.project_id == project_id, WorkflowStage.stage == "revision", WorkflowStage.status == "pending")
                        .values(status="skipped", completed_at=utcnow()))
                set_stage(session, project_id, agent.stage, "running")
            extra = {"sleep": self.sleep} if self.sleep else {}
            visit = f"{key}:{counters[key]}"
            try:
                result = agent.run(AgentContext(project_id, self.llm, run_id, visit, feedback.pop(key, ""), options, self.check, **extra))
            except Exception:
                with session_scope() as session:
                    set_stage(session, project_id, agent.stage, "failed")
                raise
            with session_scope() as session:
                set_stage(session, project_id, agent.stage, "completed")
                failed_check = key == "integrity" and not result.signals.get("passed")
                if key != "correction" and not failed_check:
                    log_event(session, project_id, "MILESTONE_COMPLETED", BY_KEY[agent.stage].milestone, status="completed",
                              dedupe_key=f"milestone:{run_id}:{visit}")
                signals["max_revisions"] = session.get(Project, project_id).max_revision_cycles
            return {"signals": signals | result.signals, "counters": counters, "limits": limits, "feedback": feedback, "late": late}

        return node

    def _gate_node(self, gate: str):
        def node(state: ResearchState) -> dict[str, Any]:
            project_id, run_id = state["project_id"], state["run_id"]
            decisions, counters = dict(state.get("decision") or {}), dict(state.get("counters") or {})
            signals, feedback, limits = dict(state.get("signals") or {}), dict(state.get("feedback") or {}), dict(state.get("limits") or {})
            with session_scope() as session:
                project = session.get(Project, project_id)
                needed = gate == "integrity" or project.mode == "guided" or (gate == "final" and project.require_final_approval)
            if not needed:
                return {"decision": decisions | {gate: "skipped"}, "signals": signals | {"changed": False}}
            counters[f"gate_{gate}"] = counters.get(f"gate_{gate}", 0) + 1
            approval_id = approval_manager.open_request(project_id, run_id, gate, counters[f"gate_{gate}"])
            answer = interrupt({"approval_id": approval_id})  # execution stops here until a decision exists
            decisions[gate] = answer["decision"]
            if answer["decision"] in {"rejected", "revision_requested"}:
                note = answer["feedback"] or "The researcher rejected this version. Propose a clearly different one."
                if gate in {"final", "integrity"}:
                    self._add_comment(project_id, approval_id, note)
                else:
                    feedback[routing.GATES[gate][0]] = note
            limits = {}  # a human decision allows a fresh set of automatic attempts
            with session_scope() as session:
                signals["changed"] = gate == "final" and manuscript_hash(session, project_id) != signals.get("hash")
            return {"decision": decisions, "counters": counters, "feedback": feedback, "limits": limits, "signals": signals}

        return node

    @staticmethod
    def _add_comment(project_id: str, approval_id: int, text: str) -> None:
        marker = f"approval {approval_id}"
        with session_scope() as session:
            if session.scalar(select(ReviewerComment.id).where(ReviewerComment.project_id == project_id, ReviewerComment.category == marker)):
                return
            last = max((c.round for c in rows(session, ReviewerComment, project_id)), default=1)
            session.add(ReviewerComment(project_id=project_id, round=last, source="researcher", severity="major", category=marker,
                                        comment=text, recommendation="Follow the researcher's instruction."))

    def _export_node(self, state: ResearchState) -> dict[str, Any]:
        project_id, run_id = state["project_id"], state["run_id"]
        with session_scope() as session:
            set_stage(session, project_id, "export", "running")
        extra = {"sleep": self.sleep} if self.sleep else {}
        try:
            result = DocumentGenerator().run(AgentContext(project_id, self.llm, run_id, "export:1", check=self.check, **extra))
        except Exception:
            with session_scope() as session:
                set_stage(session, project_id, "export", "failed")
            raise
        files = result.signals["files"]
        with session_scope() as session:
            set_stage(session, project_id, "export", "completed")
            unfinished = session.scalars(select(WorkflowStage.stage).where(
                WorkflowStage.project_id == project_id, WorkflowStage.status.not_in(["completed", "skipped"]))).all()
            if unfinished or not {"docx", "pdf"} <= set(files):
                raise RuntimeError(f"The project cannot be completed. Unfinished stages: {', '.join(unfinished) or 'documents'}")
            project = session.get(Project, project_id)
            project.status, project.completed_at = "completed", utcnow()
            review, usage = latest(session, ReviewSummary, project_id), usage_report(session, project_id)
            report = latest(session, IntegrityReport, project_id)
            base = get_settings().dashboard_url.rstrip("/")
            links = {name.upper(): f"{base}/?download={sign_download(files[name])}" for name in ("docx", "pdf")} if has_secret_key() else {}
            message = (f"All stages are complete.\nFinal review status: {review.recommendation if review else 'not available'}\n"
                       f"Integrity check: passed with {len(report.issues)} warnings\n"
                       f"API calls: {usage['calls']}, tokens: {usage['total_tokens']:,}, estimated cost: ${usage['cost_usd']:.2f}")
            if not links:
                message += "\nOpen the Final Export page to download the files."
            log_event(session, project_id, "PROJECT_COMPLETED", message, status="completed", data={"files": files, "links": links},
                      dedupe_key=f"completed:{run_id}")
        return {"signals": {**(state.get("signals") or {}), "files": files}}

    # ------------------------------------------------------------ execution
    def advance(self, project_id: str, run_id: str, start_at: str = "planning") -> str:
        """Move a run forward until it finishes or needs a decision. Safe to call again after any interruption."""
        config = {"configurable": {"thread_id": run_id}, "recursion_limit": 200}
        snapshot = self.graph.get_state(config)
        if not snapshot.created_at:
            request: Any = {"project_id": project_id, "run_id": run_id, "start_at": start_at}
        elif not snapshot.next:
            return "completed"
        elif snapshot.interrupts:
            with session_scope() as session:
                approval = session.get(ApprovalRequest, snapshot.interrupts[0].value["approval_id"])
                if approval.status == "pending":
                    return "waiting_approval"
                request = Command(resume={"decision": approval.status, "feedback": approval.feedback})
                log_event(session, project_id, "WORKFLOW_RESUMED", f"Continuing after: {approval.title}.", status="running",
                          dedupe_key=f"resumed:{approval.id}")
        else:
            request = None  # continue from the last checkpoint
        for step in self.graph.stream(request, config, stream_mode="updates"):
            if "__interrupt__" in step:
                return "waiting_approval"
            self._index_checkpoint(project_id, run_id, config, next(iter(step)))
        return "completed"

    def _index_checkpoint(self, project_id: str, run_id: str, config: dict, node: str) -> None:
        snapshot = self.graph.get_state(config)
        with session_scope() as session:
            session.add(WorkflowCheckpoint(project_id=project_id, run_id=run_id, node=node,
                                           checkpoint_id=snapshot.config["configurable"].get("checkpoint_id", ""),
                                           state={k: v for k, v in snapshot.values.items() if k in ("signals", "counters", "limits", "decision", "late")}))
