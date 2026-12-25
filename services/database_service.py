"""Project management and file storage used by both the frontend and the worker."""
from __future__ import annotations

import hashlib
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from database import models as m
from database.schema import session_scope
from services.security import safe_filename

EDITABLE = {"title", "topic", "domain", "description", "initial_objectives", "research_type", "target_venue",
            "citation_style", "mode", "language", "require_final_approval", "max_revision_cycles",
            "budget_warning_usd", "budget_limit_usd", "layout"}
ACTIVE = {"queued", "running", "waiting_approval"}


def default_user(session: Session) -> m.User:
    user = session.scalar(select(m.User).order_by(m.User.id).limit(1))
    if user is None:
        user = m.User(username="researcher")
        session.add(user)
        session.flush()
    return user


def get_preferences(session: Session, user_id: int) -> m.NotificationPreference:
    preferences = session.get(m.NotificationPreference, user_id)
    if preferences is None:
        preferences = m.NotificationPreference(user_id=user_id)
        session.add(preferences)
        session.flush()
    return preferences


def create_project(**fields: Any) -> str:
    unknown = set(fields) - EDITABLE
    if unknown:
        raise ValueError(f"Unknown project fields: {sorted(unknown)}")
    fields = {k: v.strip() if isinstance(v, str) else v for k, v in fields.items()}
    if not fields.get("title") or not fields.get("topic"):
        raise ValueError("A project needs a title and a research topic.")
    if fields.get("mode", "guided") not in {"guided", "autonomous"}:
        raise ValueError("Mode must be guided or autonomous.")
    for _ in range(5):
        try:
            with session_scope() as session:
                user = default_user(session)
                get_preferences(session, user.id)
                numbers = [int(i.split("-")[1]) for i in session.scalars(select(m.Project.id))]
                project = m.Project(id=f"RA-{max(numbers, default=0) + 1:03d}", user_id=user.id, **fields)
                session.add(project)
                session.flush()
                return project.id
        except IntegrityError:
            continue  # another process took this number
    raise RuntimeError("Could not allocate a project number.")


def update_project(project_id: str, **fields: Any) -> None:
    unknown = set(fields) - EDITABLE
    if unknown:
        raise ValueError(f"Unknown project fields: {sorted(unknown)}")
    with session_scope() as session:
        project = require_project(session, project_id)
        for key, value in fields.items():
            setattr(project, key, value)


def require_project(session: Session, project_id: str) -> m.Project:
    project = session.get(m.Project, project_id)
    if project is None:
        raise ValueError(f"Project {project_id} does not exist.")
    return project


def set_archived(project_id: str, archived: bool) -> None:
    with session_scope() as session:
        project = require_project(session, project_id)
        if archived and project.status in ACTIVE:
            raise ValueError("Stop the running workflow before archiving this project.")
        project.archived = archived


def delete_project(project_id: str, confirmation: str) -> None:
    """Permanent. The caller must repeat the project ID."""
    if confirmation != project_id:
        raise ValueError("Type the project ID exactly to confirm deletion.")
    with session_scope() as session:
        project = require_project(session, project_id)
        if project.status in {"queued", "running"}:
            raise ValueError("Stop the running workflow before deleting this project.")
        run_ids = set(session.scalars(select(m.WorkflowCheckpoint.run_id)
                                      .where(m.WorkflowCheckpoint.project_id == project_id)))
        if project.run_id:
            run_ids.add(project.run_id)
        session.execute(delete(m.Project).where(m.Project.id == project_id))
    from orchestration.checkpoints import delete_threads

    delete_threads(run_ids)


def duplicate_project(project_id: str) -> str:
    """Copy the brief, papers, notes and datasets. Generated content and history are not copied."""
    with session_scope() as session:
        source = require_project(session, project_id)
        fields = {k: getattr(source, k) for k in EDITABLE}
    fields["title"] = f"{fields['title']} (copy)"
    new_id = create_project(**fields)
    with session_scope() as session:
        files: dict[int, int] = {}
        for old in session.scalars(select(m.StoredFile).where(
                m.StoredFile.project_id == project_id, m.StoredFile.category.in_(["paper", "dataset"]))):
            files[old.id] = save_file(session, new_id, old.category, old.name, old.mime, old.data).id
        for paper in session.scalars(select(m.Paper).where(m.Paper.project_id == project_id)):
            copy = _clone(paper, new_id)
            copy.file_id = files.get(paper.file_id)
            session.add(copy)
            session.flush()
            for child in (m.LiteratureFinding, m.DocumentChunk):
                for row in session.scalars(select(child).where(child.paper_id == paper.id)):
                    clone = _clone(row, new_id)
                    clone.paper_id = copy.id
                    session.add(clone)
        for dataset in session.scalars(select(m.Dataset).where(m.Dataset.project_id == project_id)):
            clone = _clone(dataset, new_id)
            clone.file_id = files[dataset.file_id]
            session.add(clone)
        for note in session.scalars(select(m.ResearchNote).where(m.ResearchNote.project_id == project_id)):
            session.add(_clone(note, new_id))
    return new_id


def _clone(row: Any, project_id: str) -> Any:
    values = {c.key: getattr(row, c.key) for c in row.__mapper__.column_attrs if c.key not in {"id", "created_at"}}
    values["project_id"] = project_id
    return type(row)(**values)


def save_file(session: Session, project_id: str, category: str, name: str, mime: str, data: bytes) -> m.StoredFile:
    stored = m.StoredFile(project_id=project_id, category=category, name=safe_filename(name), mime=mime,
                          size=len(data), sha256=hashlib.sha256(data).hexdigest(), data=data)
    session.add(stored)
    session.flush()
    return stored


def next_paper_number(session: Session, project_id: str) -> int:
    return (session.scalar(select(func.max(m.Paper.number)).where(m.Paper.project_id == project_id)) or 0) + 1


def latest(session: Session, model: Any, project_id: str) -> Any:
    return session.scalar(select(model).where(model.project_id == project_id).order_by(model.id.desc()).limit(1))


def rows(session: Session, model: Any, project_id: str, *where: Any, order: Any = None) -> list[Any]:
    query = select(model).where(model.project_id == project_id, *where)
    return list(session.scalars(query.order_by(order if order is not None else model.id)))
