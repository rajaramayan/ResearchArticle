"""Background worker. Run with: python -m workers.agent_worker"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import socket
import threading
import uuid

from sqlalchemy import select

from agents.base import AgentContext
from agents.data_analyst import DataAnalyst
from agents.paper_writer import PaperWriter
from agents.reference_verifier import ReferenceVerifier
from config import get_settings
from database.models import ApprovalRequest, ExecutionEvent, Job, Project
from database.schema import session_scope, upgrade_database
from monitoring.event_logger import log_event
from orchestration.checkpoints import open_checkpointer
from orchestration.workflow import Workflow
from services import document_service
from services.anthropic_service import LLM, AnthropicService
from services.errors import JobCancelled, WorkerStopping
from services.security import configure_logging, redact
from workers import job_queue
from workers.scheduler import start_background_loops

log = logging.getLogger("worker")


class Worker:
    def __init__(self, llm: LLM | None = None, stop: threading.Event | None = None) -> None:
        self.llm = llm or AnthropicService()
        self.stop = stop or threading.Event()
        self.worker_id = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"[:100]

    def run_forever(self) -> None:
        log.info("Worker %s started", self.worker_id)
        threads = start_background_loops(self.stop)
        threads.append(threading.Thread(target=self._heartbeat, daemon=True))
        threads[-1].start()
        while not self.stop.is_set():
            try:
                worked = self.run_once()
            except Exception:
                log.exception("The job loop failed and will continue")
                worked = False
            if not worked:
                self.stop.wait(get_settings().worker_poll_seconds)
        for thread in threads:
            thread.join(timeout=35)
        log.info("Worker stopped")

    def _heartbeat(self) -> None:
        while not self.stop.is_set():
            try:
                job_queue.heartbeat(self.worker_id)
            except Exception:
                log.exception("Heartbeat failed")
            self.stop.wait(20)

    def run_once(self) -> bool:
        """Process one job. Returns False when the queue is empty."""
        job = job_queue.claim(self.worker_id)
        if job is None:
            return False
        log.info("Job %s (%s) for %s, attempt %s", job.id, job.kind, job.project_id, job.attempts)
        lost, done = threading.Event(), threading.Event()

        def keep_lease() -> None:
            while not done.wait(get_settings().job_lease_seconds / 4):
                try:
                    if not job_queue.renew(job.id, self.worker_id):
                        lost.set()
                        return
                except Exception:
                    log.exception("Lease renewal failed and will be tried again")

        keeper = threading.Thread(target=keep_lease, daemon=True)
        keeper.start()

        def check() -> None:
            if self.stop.is_set() or lost.is_set():
                raise WorkerStopping()
            if job_queue.is_cancelled(job.id):
                raise JobCancelled()

        try:
            self._run(job, check)
            job_queue.finish(job.id, self.worker_id, "succeeded")
        except WorkerStopping:
            if not lost.is_set():
                job_queue.release(job.id, self.worker_id)
        except JobCancelled:
            job_queue.finish(job.id, self.worker_id, "cancelled")
            if job.kind == "workflow":
                self._set_status(job, "cancelled", "WORKFLOW_CANCELLED", "The workflow was stopped by the researcher.")
        except Exception as exc:
            log.error("Job %s failed: %s", job.id, redact(str(exc)), exc_info=log.isEnabledFor(logging.DEBUG))
            job_queue.finish(job.id, self.worker_id, "failed", redact(str(exc))[:2000])
            if job.kind == "workflow":
                self._set_status(job, "failed", "WORKFLOW_FAILED", str(exc) or type(exc).__name__)
        finally:
            done.set()
            keeper.join(timeout=5)
        return True

    def _run(self, job: Job, check) -> None:
        if job.kind == "workflow":
            with session_scope() as session:
                project = session.get(Project, job.project_id)
                if project.run_id != job.payload["run_id"]:
                    return  # replaced by a newer run
                project.status = "running"
            with open_checkpointer() as checkpointer:
                outcome = Workflow(self.llm, checkpointer, check).advance(job.project_id, job.payload["run_id"], job.payload.get("start_at", "planning"))
            with session_scope() as session:
                # The researcher may have decided while the pause was being saved; then a follow-up job is
                # already queued and the project must stay in that state.
                waiting = outcome == "waiting_approval"
                if not waiting or session.scalar(select(ApprovalRequest.id).where(
                        ApprovalRequest.run_id == job.payload["run_id"], ApprovalRequest.status == "pending")):
                    session.get(Project, job.project_id).status = outcome
                else:
                    session.get(Project, job.project_id).status = "queued"
            return
        context = AgentContext(job.project_id, self.llm, check=check, feedback=job.payload.get("feedback", ""))
        if job.kind == "section":
            context.options["section"] = job.payload["section"]
            PaperWriter().run(context)
        elif job.kind == "analysis":
            context.options["without_ai"] = bool(job.payload.get("without_ai"))
            DataAnalyst().run(context)
        elif job.kind == "references":
            ReferenceVerifier().run(context)
        elif job.kind == "export":
            with session_scope() as session:
                document_service.export(session, job.project_id)
        else:
            raise ValueError(f"Unknown job type {job.kind}")

    @staticmethod
    def _set_status(job: Job, status: str, event: str, message: str) -> None:
        with session_scope() as session:
            session.get(Project, job.project_id).status = status
            # The failing agent has already sent an error notification with the details.
            reported = event == "WORKFLOW_FAILED" and _agent_reported(session, job.project_id, message)
            log_event(session, job.project_id, event, message, status=status, retry_count=job.attempts, data={"notify": not reported})


def _agent_reported(session, project_id: str, message: str) -> bool:
    last = session.scalar(select(ExecutionEvent).where(ExecutionEvent.project_id == project_id, ExecutionEvent.event_type == "AGENT_FAILED")
                          .order_by(ExecutionEvent.timestamp.desc()).limit(1))
    return bool(last and last.message == redact(message))


def main() -> None:
    parser = argparse.ArgumentParser(description="ResearchAgent AI background worker")
    parser.add_argument("--once", action="store_true", help="process waiting jobs, then exit")
    arguments = parser.parse_args()
    configure_logging("worker")
    upgrade_database()
    worker = Worker()

    def shut_down(*_: object) -> None:
        log.info("Stopping after the current step")
        worker.stop.set()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), shut_down)
    if arguments.once:
        while worker.run_once():
            pass
    else:
        worker.run_forever()


if __name__ == "__main__":
    main()
