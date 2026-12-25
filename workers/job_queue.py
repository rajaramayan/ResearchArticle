"""Database-backed job queue with leases. Works across processes and hosts."""
from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session, aliased

from config import get_settings
from database.models import Job, Project, WorkerHeartbeat, utcnow
from database.schema import session_scope

OPEN = ("queued", "running")


def submit(session: Session, project_id: str, kind: str, payload: dict[str, Any] | None = None) -> Job:
    """Queue a job. An identical job that is still open is returned instead of duplicated."""
    for job in session.scalars(select(Job).where(Job.project_id == project_id, Job.kind == kind,
                                                 Job.status.in_(OPEN))):
        if job.payload == (payload or {}) and not job.cancel_requested:
            return job
    job = Job(project_id=project_id, kind=kind, payload=payload or {})
    session.add(job)
    session.flush()
    return job


def claim(worker_id: str) -> Job | None:
    """Take the oldest available job whose project has nothing running."""
    recover_expired()
    now = utcnow()
    other = aliased(Job)
    busy = select(other.id).where(other.project_id == Job.project_id, other.status == "running").exists()
    with session_scope() as session:
        candidates = session.scalars(select(Job.id).where(Job.status == "queued", Job.available_at <= now, ~busy)
                                     .order_by(Job.created_at).limit(5)).all()
        for job_id in candidates:
            # Lock the project row so two workers cannot start two jobs for one project.
            project_id = session.scalar(select(Job.project_id).where(Job.id == job_id))
            session.scalar(select(Project.id).where(Project.id == project_id).with_for_update())
            claimed = session.execute(
                update(Job).where(Job.id == job_id, Job.status == "queued", ~busy)
                .values(status="running", worker_id=worker_id, attempts=Job.attempts + 1,
                        lease_until=now + timedelta(seconds=get_settings().job_lease_seconds))
                .execution_options(synchronize_session=False))
            if claimed.rowcount == 1:
                return session.get(Job, job_id, populate_existing=True)
    return None


def renew(job_id: str, worker_id: str) -> bool:
    """Extend the lease. False means another worker now owns the job."""
    with session_scope() as session:
        result = session.execute(update(Job).where(Job.id == job_id, Job.worker_id == worker_id, Job.status == "running")
                                 .values(lease_until=utcnow() + timedelta(seconds=get_settings().job_lease_seconds)))
        return result.rowcount == 1


def finish(job_id: str, worker_id: str, status: str, error: str = "") -> bool:
    with session_scope() as session:
        result = session.execute(update(Job).where(Job.id == job_id, Job.worker_id == worker_id, Job.status == "running")
                                 .values(status=status, error=error, finished_at=utcnow(), lease_until=None))
        return result.rowcount == 1


def release(job_id: str, worker_id: str) -> None:
    """Return a job to the queue during a graceful shutdown. Does not use up an attempt."""
    with session_scope() as session:
        session.execute(update(Job).where(Job.id == job_id, Job.worker_id == worker_id, Job.status == "running")
                        .values(status="queued", worker_id=None, lease_until=None, attempts=Job.attempts - 1))


def recover_expired() -> int:
    """Requeue jobs whose worker disappeared; fail those that keep crashing the worker."""
    from monitoring.event_logger import log_event

    recovered = 0
    with session_scope() as session:
        for job in session.scalars(select(Job).where(Job.status == "running", Job.lease_until < utcnow())):
            values: dict[str, Any] = {"status": "queued", "worker_id": None, "lease_until": None}
            exhausted = job.attempts >= job.max_attempts
            if exhausted:
                values = {"status": "failed", "error": "The worker stopped repeatedly during this job.",
                          "finished_at": utcnow(), "lease_until": None}
            changed = session.execute(update(Job).where(Job.id == job.id, Job.status == "running",
                                                        Job.lease_until < utcnow()).values(**values)
                                      .execution_options(synchronize_session=False)).rowcount
            if not changed:
                continue
            recovered += 1
            if exhausted:
                session.execute(update(Project).where(Project.id == job.project_id).values(status="failed"))
                log_event(session, job.project_id, "WORKFLOW_FAILED", values["error"], status="failed",
                          retry_count=job.attempts, dedupe_key=f"jobdead:{job.id}")
            else:
                log_event(session, job.project_id, "RETRY_STARTED",
                          "The worker stopped unexpectedly. The job continues from its last checkpoint.",
                          status="recovering", retry_count=job.attempts,
                          dedupe_key=f"recover:{job.id}:{job.attempts}")
    return recovered


def request_cancel(session: Session, project_id: str) -> int:
    """Queued jobs stop immediately; running jobs stop at the next safe point."""
    count = 0
    for job in session.scalars(select(Job).where(Job.project_id == project_id, Job.status.in_(OPEN))):
        job.cancel_requested = True
        if job.status == "queued":
            job.status, job.finished_at = "cancelled", utcnow()
        count += 1
    return count


def is_cancelled(job_id: str) -> bool:
    with session_scope() as session:
        return bool(session.scalar(select(Job.cancel_requested).where(Job.id == job_id)))


def heartbeat(worker_id: str) -> None:
    with session_scope() as session:
        session.merge(WorkerHeartbeat(worker_id=worker_id, last_seen=utcnow()))


def worker_online(session: Session) -> bool:
    last = session.scalar(select(WorkerHeartbeat.last_seen).order_by(WorkerHeartbeat.last_seen.desc()).limit(1))
    return bool(last and last > utcnow() - timedelta(seconds=90))
