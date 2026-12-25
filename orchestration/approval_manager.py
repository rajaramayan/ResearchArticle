"""Approval requests, researcher decisions and run control."""
from __future__ import annotations

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from agents import knowledge as k
from database.models import (
    ApprovalRequest, ExperimentResult, IntegrityReport, ManuscriptSection, Project, ResearchPlan, ReviewSummary, new_id, utcnow,
)
from database.schema import session_scope
from monitoring.event_logger import log_event
from monitoring.progress_tracker import reset_stages
from orchestration.stages import ORDER
from services.database_service import latest, require_project, rows
from workers import job_queue

TITLES = {"problem": "Research problem", "objectives": "Research objectives", "gaps": "Research gaps", "methodology": "Research methodology",
          "findings": "Experimental findings", "structure": "Manuscript structure", "integrity": "Integrity check needs your attention",
          "final": "Final manuscript"}
DECISIONS = {"approve": "approved", "reject": "rejected", "revise": "revision_requested", "continue": "continued"}


def gate_summary(session: Session, project_id: str, gate: str) -> str:
    if gate == "problem":
        plan = latest(session, ResearchPlan, project_id)
        return f"{plan.problem}\n\nSignificance: {plan.significance}"
    if gate == "objectives":
        return k.plan(session, project_id).split("\n\n", 1)[1]
    if gate == "gaps":
        return k.gaps(session, project_id).removeprefix("# Research gaps\n")
    if gate == "methodology":
        return k.methodology(session, project_id).removeprefix("# ")
    if gate == "findings":
        texts = [f"{r.title}\n{r.content.get('text', '')}" for r in rows(session, ExperimentResult, project_id, ExperimentResult.kind == "interpretation")]
        return "\n\n".join(texts) or ("No results are available. Approve to continue with results marked as missing, or add a dataset on the "
                                      "Data Analysis page and choose Request revision.")
    if gate == "structure":
        sections = rows(session, ManuscriptSection, project_id, order=ManuscriptSection.position)
        title = next((s.content for s in sections if s.key == "title"), "")
        return f"Title: {title}\n\n" + "\n\n".join(f"{s.title}\n{s.outline}" for s in sections if s.outline)
    report = latest(session, IntegrityReport, project_id)
    problems = "\n".join(f"- {i['severity']}: {i['problem']}" for i in report.issues) if report else ""
    if gate == "integrity":
        return ("Automatic repair did not solve every problem. Edit the manuscript, or confirm a correct number in the research notes, then approve "
                f"to run the check again. Request revision to let the agent try with your instructions.\n\n{problems}")
    review = latest(session, ReviewSummary, project_id)
    return (f"The manuscript is ready for your final review. Integrity check: passed. Last peer review: "
            f"{review.recommendation if review else 'not available'}.\n\nRemaining warnings:\n{problems or 'None'}")


def open_request(project_id: str, run_id: str, gate: str, round_: int) -> int:
    """Create the request once. Repeating the call after a crash returns the same request."""
    with session_scope() as session:
        existing = session.scalar(select(ApprovalRequest).where(
            ApprovalRequest.run_id == run_id, ApprovalRequest.gate == gate, ApprovalRequest.round == round_))
        if existing:
            return existing.id
        request = ApprovalRequest(project_id=project_id, run_id=run_id, gate=gate, round=round_, title=TITLES[gate],
                                  summary=gate_summary(session, project_id, gate))
        session.add(request)
        session.flush()
        excerpt = request.summary if len(request.summary) <= 700 else request.summary[:700].rsplit(" ", 1)[0] + " …"
        log_event(session, project_id, "WORKFLOW_PAUSED", f"Waiting for a decision: {TITLES[gate]}.", status="waiting_approval",
                  dedupe_key=f"pause:{run_id}:{gate}:{round_}")
        log_event(session, project_id, "APPROVAL_REQUIRED", f"{TITLES[gate]}\n\n{excerpt}\n\nOpen the dashboard to decide.", status="waiting_approval",
                  data={"approval_id": request.id, "gate": gate}, dedupe_key=f"approval:{run_id}:{gate}:{round_}")
        return request.id


def decide(approval_id: int, decision: str, feedback: str = "") -> None:
    """Record the researcher's decision and queue the workflow. Each request accepts one decision."""
    if decision not in DECISIONS:
        raise ValueError(f"Decision must be one of {', '.join(DECISIONS)}.")
    feedback = feedback.strip()
    if decision == "revise" and not feedback:
        raise ValueError("Describe what should change.")
    status = DECISIONS[decision]
    with session_scope() as session:
        changed = session.execute(update(ApprovalRequest).where(ApprovalRequest.id == approval_id, ApprovalRequest.status == "pending")
                                  .values(status=status, feedback=feedback, decided_at=utcnow()))
        if changed.rowcount != 1:
            raise ValueError("This request has already been decided.")
        request = session.get(ApprovalRequest, approval_id, populate_existing=True)
        project = require_project(session, request.project_id)
        if project.run_id != request.run_id:
            raise ValueError("This request belongs to an older run.")
        positive = status in {"approved", "continued"}
        log_event(session, project.id, "APPROVAL_GRANTED" if positive else "APPROVAL_REJECTED",
                  f"{request.title}: {status.replace('_', ' ')}." + (f" {feedback}" if feedback else ""), status=status,
                  dedupe_key=f"decision:{approval_id}")
        if status == "approved" and request.gate != "integrity":
            log_event(session, project.id, "MILESTONE_COMPLETED", f"{request.title} approved", status="completed",
                      dedupe_key=f"milestone-approval:{approval_id}")
        project.status = "queued"
        job_queue.submit(session, project.id, "workflow", {"run_id": request.run_id, "approval_id": approval_id})


def start_run(project_id: str, start_at: str = "planning") -> str:
    """Begin a new run. Content from stages before `start_at` is reused."""
    if start_at not in ORDER:
        raise ValueError(f"Unknown stage {start_at}.")
    with session_scope() as session:
        project = require_project(session, project_id)
        if project.archived:
            raise ValueError("Restore the project from the archive first.")
        if project.status in {"queued", "running"}:
            raise ValueError("A workflow is already running for this project.")
        done = {s["key"] for s in _stages(session, project_id) if s["status"] in {"completed", "skipped"}}
        missing = [s for s in ORDER[:ORDER.index(start_at)] if s not in done]
        if missing:
            raise ValueError(f"The workflow cannot start there: {missing[0].replace('_', ' ')} has not been completed.")
        session.execute(update(ApprovalRequest).where(ApprovalRequest.project_id == project_id, ApprovalRequest.status == "pending")
                        .values(status="cancelled", decided_at=utcnow()))
        run_id = new_id()
        project.run_id, project.status, project.completed_at = run_id, "queued", None
        project.started_at, project.current_stage = utcnow(), start_at
        reset_stages(session, project_id, start_at)
        job_queue.submit(session, project_id, "workflow", {"run_id": run_id, "start_at": start_at})
        log_event(session, project_id, "PROJECT_STARTED", f"The workflow was started in {project.mode} mode.", status="queued",
                  dedupe_key=f"started:{run_id}")
        return run_id


def _stages(session: Session, project_id: str) -> list[dict]:
    from monitoring.progress_tracker import snapshot

    return snapshot(session, project_id)["stages"]


def continue_run(project_id: str) -> None:
    """Resume a failed or stopped run from its last checkpoint."""
    with session_scope() as session:
        project = require_project(session, project_id)
        if project.status not in {"failed", "cancelled"} or not project.run_id:
            raise ValueError("There is no stopped run to continue.")
        project.status = "queued"
        job_queue.submit(session, project_id, "workflow", {"run_id": project.run_id, "start_at": project.current_stage or "planning"})


def stop_run(project_id: str) -> None:
    with session_scope() as session:
        project = require_project(session, project_id)
        if project.status not in {"queued", "running"}:
            raise ValueError("Nothing is running.")
        was_queued = project.status == "queued"
        job_queue.request_cancel(session, project_id)
        if was_queued:
            project.status = "cancelled"
            log_event(session, project_id, "WORKFLOW_CANCELLED", "The workflow was stopped by the researcher.", status="cancelled")


def is_active(session: Session, project_id: str) -> bool:
    return session.get(Project, project_id).status in {"queued", "running"}
