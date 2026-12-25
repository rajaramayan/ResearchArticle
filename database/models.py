"""SQLAlchemy models. Every research table carries project_id so projects stay isolated."""
from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON, Boolean, Date, DateTime, Float, ForeignKey, Index, Integer, LargeBinary, String, Text,
    TypeDecorator, UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex


class UTCDateTime(TypeDecorator):
    """Timezone-aware datetimes on every backend (SQLite drops the offset otherwise)."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("Naive datetimes are not allowed")
        return value.astimezone(timezone.utc)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON, datetime: UTCDateTime}


class ProjectScoped:
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(100), unique=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Project(Base):
    __tablename__ = "projects"
    id: Mapped[str] = mapped_column(String(20), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    title: Mapped[str] = mapped_column(String(500))
    topic: Mapped[str] = mapped_column(Text)
    domain: Mapped[str] = mapped_column(String(200), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    initial_objectives: Mapped[str] = mapped_column(Text, default="")
    research_type: Mapped[str] = mapped_column(String(100), default="")
    target_venue: Mapped[str] = mapped_column(String(300), default="")
    citation_style: Mapped[str] = mapped_column(String(30), default="APA")
    mode: Mapped[str] = mapped_column(String(20), default="guided")
    language: Mapped[str] = mapped_column(String(50), default="English (UK)")
    require_final_approval: Mapped[bool] = mapped_column(Boolean, default=True)
    max_revision_cycles: Mapped[int] = mapped_column(Integer, default=2)
    budget_warning_usd: Mapped[float | None] = mapped_column(Float, default=None)
    budget_limit_usd: Mapped[float | None] = mapped_column(Float, default=None)
    layout: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # draft, queued, running, waiting_approval, failed, cancelled, completed
    status: Mapped[str] = mapped_column(String(30), default="draft", index=True)
    current_stage: Mapped[str | None] = mapped_column(String(50), default=None)
    run_id: Mapped[str | None] = mapped_column(String(32), default=None)
    archived: Mapped[bool] = mapped_column(Boolean, default=False)
    started_at: Mapped[datetime | None] = mapped_column(default=None)
    completed_at: Mapped[datetime | None] = mapped_column(default=None)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)

    papers: Mapped[list["Paper"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)
    sections: Mapped[list["ManuscriptSection"]] = relationship(cascade="all, delete-orphan", passive_deletes=True)


class ResearchPlan(ProjectScoped, Base):
    __tablename__ = "research_plans"
    problem: Mapped[str] = mapped_column(Text)
    significance: Mapped[str] = mapped_column(Text, default="")
    domain: Mapped[str] = mapped_column(String(200), default="")
    contributions: Mapped[list[Any]] = mapped_column(default=list)
    proposal: Mapped[list[Any]] = mapped_column(default=list)
    keywords: Mapped[list[Any]] = mapped_column(default=list)


class ResearchObjective(ProjectScoped, Base):
    __tablename__ = "research_objectives"
    kind: Mapped[str] = mapped_column(String(20))  # objective, question, hypothesis
    text: Mapped[str] = mapped_column(Text)
    position: Mapped[int] = mapped_column(Integer, default=0)


class Paper(ProjectScoped, Base):
    __tablename__ = "papers"
    __table_args__ = (UniqueConstraint("project_id", "identity_key", name="uq_paper_identity"),)
    number: Mapped[int] = mapped_column(Integer)  # citation token is [@P<number>]
    identity_key: Mapped[str] = mapped_column(String(400))
    title: Mapped[str] = mapped_column(Text)
    authors: Mapped[list[Any]] = mapped_column(default=list)
    year: Mapped[int | None] = mapped_column(Integer, default=None)
    journal: Mapped[str] = mapped_column(Text, default="")
    volume: Mapped[str] = mapped_column(String(50), default="")
    issue: Mapped[str] = mapped_column(String(50), default="")
    pages: Mapped[str] = mapped_column(String(50), default="")
    publisher: Mapped[str] = mapped_column(Text, default="")
    doi: Mapped[str | None] = mapped_column(String(300), default=None)
    url: Mapped[str] = mapped_column(Text, default="")
    pdf_url: Mapped[str] = mapped_column(Text, default="")
    abstract: Mapped[str] = mapped_column(Text, default="")
    source: Mapped[str] = mapped_column(String(100), default="")
    pub_type: Mapped[str] = mapped_column(String(100), default="")
    relevance: Mapped[float | None] = mapped_column(Float, default=None)
    theme: Mapped[str] = mapped_column(String(300), default="")
    selected: Mapped[bool] = mapped_column(Boolean, default=False)
    # verified, unverified, incomplete
    source_status: Mapped[str] = mapped_column(String(20), default="unverified")
    file_id: Mapped[int | None] = mapped_column(Integer, default=None)


class LiteratureFinding(ProjectScoped, Base):
    __tablename__ = "literature_findings"
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    summary: Mapped[str] = mapped_column(Text, default="")
    methods: Mapped[str] = mapped_column(Text, default="")
    findings: Mapped[str] = mapped_column(Text, default="")
    limitations: Mapped[str] = mapped_column(Text, default="")
    basis: Mapped[str] = mapped_column(String(20), default="abstract")  # abstract, full_text


class DocumentChunk(ProjectScoped, Base):
    __tablename__ = "document_chunks"
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    page: Mapped[int] = mapped_column(Integer)
    position: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)


class ResearchNote(ProjectScoped, Base):
    __tablename__ = "research_notes"
    text: Mapped[str] = mapped_column(Text)


class LiteratureReview(ProjectScoped, Base):
    __tablename__ = "literature_reviews"
    content: Mapped[str] = mapped_column(Text)
    trends: Mapped[list[Any]] = mapped_column(default=list)
    contradictions: Mapped[list[Any]] = mapped_column(default=list)


class ResearchGap(ProjectScoped, Base):
    __tablename__ = "research_gaps"
    kind: Mapped[str] = mapped_column(String(30))
    description: Mapped[str] = mapped_column(Text)
    significance: Mapped[str] = mapped_column(Text, default="")
    contribution: Mapped[str] = mapped_column(Text, default="")
    evidence: Mapped[str] = mapped_column(Text, default="")
    paper_numbers: Mapped[list[Any]] = mapped_column(default=list)
    status: Mapped[str] = mapped_column(String(20), default="hypothesis")  # supported, hypothesis


class Methodology(ProjectScoped, Base):
    __tablename__ = "methodologies"
    content: Mapped[dict[str, Any]] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(String(20), default="proposed")


class Dataset(ProjectScoped, Base):
    __tablename__ = "datasets"
    name: Mapped[str] = mapped_column(String(300))
    file_id: Mapped[int] = mapped_column(Integer)
    profile: Mapped[dict[str, Any]] = mapped_column(default=dict)
    config: Mapped[dict[str, Any]] = mapped_column(default=dict)


class ExperimentResult(ProjectScoped, Base):
    __tablename__ = "experiment_results"
    dataset_id: Mapped[int | None] = mapped_column(Integer, default=None)
    kind: Mapped[str] = mapped_column(String(20))  # table, figure, interpretation
    title: Mapped[str] = mapped_column(Text)
    content: Mapped[dict[str, Any]] = mapped_column(default=dict)
    file_id: Mapped[int | None] = mapped_column(Integer, default=None)
    origin: Mapped[str] = mapped_column(String(20), default="computed")  # computed, researcher


class ManuscriptSection(ProjectScoped, Base):
    __tablename__ = "manuscript_sections"
    __table_args__ = (UniqueConstraint("project_id", "key", name="uq_section_key"),)
    key: Mapped[str] = mapped_column(String(50))
    title: Mapped[str] = mapped_column(String(300))
    position: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text, default="")
    outline: Mapped[str] = mapped_column(Text, default="")
    approved: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class Reference(ProjectScoped, Base):
    __tablename__ = "references"
    __table_args__ = (UniqueConstraint("project_id", "paper_id", name="uq_reference_paper"),)
    paper_id: Mapped[int] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"))
    # verified, partially_verified, unverified, incomplete
    status: Mapped[str] = mapped_column(String(30), default="unverified")
    checked_against: Mapped[str] = mapped_column(String(100), default="")
    issues: Mapped[list[Any]] = mapped_column(default=list)
    cited: Mapped[bool] = mapped_column(Boolean, default=True)
    checked_at: Mapped[datetime | None] = mapped_column(default=None)


class ReviewerComment(ProjectScoped, Base):
    __tablename__ = "reviewer_comments"
    round: Mapped[int] = mapped_column(Integer, default=1)
    source: Mapped[str] = mapped_column(String(20), default="reviewer")  # reviewer, integrity, researcher
    severity: Mapped[str] = mapped_column(String(10))  # major, minor
    category: Mapped[str] = mapped_column(String(60), default="")
    section_key: Mapped[str] = mapped_column(String(50), default="")
    comment: Mapped[str] = mapped_column(Text)
    recommendation: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(20), default="open")  # open, addressed, unresolved, superseded
    response: Mapped[str] = mapped_column(Text, default="")


class ReviewSummary(ProjectScoped, Base):
    __tablename__ = "review_summaries"
    round: Mapped[int] = mapped_column(Integer)
    recommendation: Mapped[str] = mapped_column(String(30))
    assessment: Mapped[str] = mapped_column(Text)
    scores: Mapped[dict[str, Any]] = mapped_column(default=dict)


class RevisionRecord(ProjectScoped, Base):
    __tablename__ = "revision_records"
    kind: Mapped[str] = mapped_column(String(20))  # draft, revision, humanization, correction, manual
    section_key: Mapped[str] = mapped_column(String(50))
    original: Mapped[str] = mapped_column(Text)
    revised: Mapped[str] = mapped_column(Text)
    note: Mapped[str] = mapped_column(Text, default="")
    # applied, pending, accepted, rejected
    status: Mapped[str] = mapped_column(String(20), default="applied")


class IntegrityReport(ProjectScoped, Base):
    __tablename__ = "integrity_reports"
    passed: Mapped[bool] = mapped_column(Boolean)
    issues: Mapped[list[Any]] = mapped_column(default=list)
    checks: Mapped[list[Any]] = mapped_column(default=list)


class StoredFile(ProjectScoped, Base):
    __tablename__ = "stored_files"
    category: Mapped[str] = mapped_column(String(20), index=True)  # paper, dataset, figure, export
    name: Mapped[str] = mapped_column(String(300))
    mime: Mapped[str] = mapped_column(String(150))
    size: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64))
    data: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_claim", "status", "available_at"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(40))
    payload: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # queued, running, succeeded, failed, cancelled
    status: Mapped[str] = mapped_column(String(20), default="queued")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=5)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    worker_id: Mapped[str | None] = mapped_column(String(100), default=None)
    lease_until: Mapped[datetime | None] = mapped_column(default=None)
    available_at: Mapped[datetime] = mapped_column(default=utcnow)
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(default=None)


class WorkerHeartbeat(Base):
    __tablename__ = "worker_heartbeats"
    worker_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    last_seen: Mapped[datetime] = mapped_column(default=utcnow)


class WorkflowStage(ProjectScoped, Base):
    __tablename__ = "workflow_stages"
    __table_args__ = (UniqueConstraint("project_id", "stage", name="uq_stage"),)
    stage: Mapped[str] = mapped_column(String(50))
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending, running, completed, failed
    started_at: Mapped[datetime | None] = mapped_column(default=None)
    completed_at: Mapped[datetime | None] = mapped_column(default=None)


class AgentExecution(ProjectScoped, Base):
    __tablename__ = "agent_executions"
    run_id: Mapped[str | None] = mapped_column(String(32), default=None)
    agent: Mapped[str] = mapped_column(String(60), index=True)
    status: Mapped[str] = mapped_column(String(20), default="running")
    attempt: Mapped[int] = mapped_column(Integer, default=1)
    summary: Mapped[str] = mapped_column(Text, default="")
    error: Mapped[str] = mapped_column(Text, default="")
    finished_at: Mapped[datetime | None] = mapped_column(default=None)
    duration_seconds: Mapped[float | None] = mapped_column(Float, default=None)
    tokens: Mapped[int] = mapped_column(Integer, default=0)


class WorkflowCheckpoint(ProjectScoped, Base):
    __tablename__ = "workflow_checkpoints"
    run_id: Mapped[str] = mapped_column(String(32), index=True)
    checkpoint_id: Mapped[str] = mapped_column(String(100))
    node: Mapped[str] = mapped_column(String(60))
    state: Mapped[dict[str, Any]] = mapped_column(default=dict)


class ExecutionEvent(Base):
    __tablename__ = "execution_events"
    __table_args__ = (Index("ix_events_project_time", "project_id", "timestamp"),)
    event_id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    dedupe_key: Mapped[str] = mapped_column(String(200), unique=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    agent_name: Mapped[str] = mapped_column(String(60), default="")
    event_type: Mapped[str] = mapped_column(String(40), index=True)
    status: Mapped[str] = mapped_column(String(20), default="")
    timestamp: Mapped[datetime] = mapped_column(default=utcnow)
    message: Mapped[str] = mapped_column(Text, default="")
    execution_duration: Mapped[float | None] = mapped_column(Float, default=None)
    token_usage: Mapped[int | None] = mapped_column(Integer, default=None)
    error_details: Mapped[dict[str, Any] | None] = mapped_column(JSON, default=None)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    data: Mapped[dict[str, Any]] = mapped_column(default=dict)


class ApprovalRequest(ProjectScoped, Base):
    __tablename__ = "approval_requests"
    __table_args__ = (UniqueConstraint("run_id", "gate", "round", name="uq_approval_round"),)
    run_id: Mapped[str] = mapped_column(String(32))
    gate: Mapped[str] = mapped_column(String(30))
    round: Mapped[int] = mapped_column(Integer, default=1)
    title: Mapped[str] = mapped_column(String(200))
    summary: Mapped[str] = mapped_column(Text, default="")
    # pending, approved, rejected, revision_requested, continued, cancelled
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    feedback: Mapped[str] = mapped_column(Text, default="")
    decided_at: Mapped[datetime | None] = mapped_column(default=None)


class ApiUsage(ProjectScoped, Base):
    __tablename__ = "api_usage"
    agent: Mapped[str] = mapped_column(String(60), index=True)
    model: Mapped[str] = mapped_column(String(100))
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_write_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_read_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float | None] = mapped_column(Float, default=None)  # None when the price is unknown
    stop_reason: Mapped[str] = mapped_column(String(40), default="")
    request_id: Mapped[str] = mapped_column(String(100), default="")


class LLMCache(ProjectScoped, Base):
    __tablename__ = "llm_cache"
    cache_key: Mapped[str] = mapped_column(String(64), unique=True)
    response: Mapped[str] = mapped_column(Text)


class NotificationPreference(Base):
    __tablename__ = "notification_preferences"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    telegram: Mapped[bool] = mapped_column(Boolean, default=True)
    email: Mapped[bool] = mapped_column(Boolean, default=True)
    individual_agent_completion: Mapped[bool] = mapped_column(Boolean, default=True)
    milestone_alerts: Mapped[bool] = mapped_column(Boolean, default=True)
    approval_alerts: Mapped[bool] = mapped_column(Boolean, default=True)
    error_alerts: Mapped[bool] = mapped_column(Boolean, default=True)
    final_completion_alerts: Mapped[bool] = mapped_column(Boolean, default=True)
    daily_summary: Mapped[bool] = mapped_column(Boolean, default=True)
    daily_time: Mapped[str] = mapped_column(String(5), default="20:00")
    timezone: Mapped[str] = mapped_column(String(60), default="Asia/Kathmandu")
    daily_telegram: Mapped[bool] = mapped_column(Boolean, default=True)
    daily_email: Mapped[bool] = mapped_column(Boolean, default=True)
    # Connection values entered in the interface. Secret ones are encrypted.
    connection: Mapped[dict[str, Any]] = mapped_column(default=dict)


class NotificationDelivery(Base):
    __tablename__ = "notification_deliveries"
    __table_args__ = (
        UniqueConstraint("dedupe_key", "channel", name="uq_delivery"),
        Index("ix_delivery_due", "status", "next_attempt_at"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[str | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    dedupe_key: Mapped[str] = mapped_column(String(200))
    channel: Mapped[str] = mapped_column(String(20))
    category: Mapped[str] = mapped_column(String(40))
    subject: Mapped[str] = mapped_column(String(300))
    body: Mapped[str] = mapped_column(Text)
    # pending, sending, sent, failed, not_configured, unknown
    status: Mapped[str] = mapped_column(String(20), default="pending")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    next_attempt_at: Mapped[datetime] = mapped_column(default=utcnow)
    last_error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    sent_at: Mapped[datetime | None] = mapped_column(default=None)


class DailySummary(ProjectScoped, Base):
    __tablename__ = "daily_summaries"
    __table_args__ = (UniqueConstraint("project_id", "period_date", name="uq_daily_period"),)
    period_date: Mapped[date] = mapped_column(Date)
    period_start: Mapped[datetime] = mapped_column()
    period_end: Mapped[datetime] = mapped_column()
    content: Mapped[dict[str, Any]] = mapped_column(default=dict)
