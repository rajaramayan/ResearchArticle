"""API usage recording and reports. Costs are estimates from the configured price table."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from config import get_settings
from database.models import ApiUsage, Project
from monitoring.event_logger import log_event


def estimate_cost(model: str, input_tokens: int, output_tokens: int, cache_write: int = 0,
                  cache_read: int = 0) -> float | None:
    price = get_settings().pricing.get(model)
    if not price:
        return None
    total = (input_tokens * price["input"] + output_tokens * price["output"]
             + cache_write * price.get("cache_write", price["input"] * 1.25)
             + cache_read * price.get("cache_read", price["input"]))
    return total / 1_000_000


def usage_report(session: Session, project_id: str | None = None, start: datetime | None = None,
                 end: datetime | None = None) -> dict[str, Any]:
    query = select(func.count(ApiUsage.id), func.sum(ApiUsage.input_tokens), func.sum(ApiUsage.output_tokens),
                   func.sum(ApiUsage.cache_write_tokens), func.sum(ApiUsage.cache_read_tokens),
                   func.sum(ApiUsage.cost_usd), func.count(ApiUsage.cost_usd))
    if project_id:
        query = query.where(ApiUsage.project_id == project_id)
    if start:
        query = query.where(ApiUsage.created_at >= start)
    if end:
        query = query.where(ApiUsage.created_at < end)
    calls, inp, out, write, read, cost, priced = session.execute(query).one()
    inp, out, write, read = (int(v or 0) for v in (inp, out, write, read))
    return {"calls": calls, "input_tokens": inp + write + read, "output_tokens": out,
            "total_tokens": inp + write + read + out, "cost_usd": float(cost or 0),
            "unpriced_calls": calls - priced}


def usage_by_agent(session: Session, project_id: str) -> list[dict[str, Any]]:
    rows = session.execute(
        select(ApiUsage.agent, ApiUsage.model, func.count(ApiUsage.id),
               func.sum(ApiUsage.input_tokens + ApiUsage.cache_write_tokens + ApiUsage.cache_read_tokens),
               func.sum(ApiUsage.output_tokens), func.sum(ApiUsage.cost_usd))
        .where(ApiUsage.project_id == project_id).group_by(ApiUsage.agent, ApiUsage.model)
        .order_by(ApiUsage.agent)).all()
    return [{"agent": a, "model": m, "calls": c, "input_tokens": int(i or 0), "output_tokens": int(o or 0),
             "cost_usd": None if cost is None else float(cost)} for a, m, c, i, o, cost in rows]


def check_budget(session: Session, project_id: str) -> bool:
    """Send one warning when the threshold is passed. Returns False when the hard limit is reached."""
    project = session.get(Project, project_id)
    if project is None or (project.budget_warning_usd is None and project.budget_limit_usd is None):
        return True
    spent = usage_report(session, project_id)["cost_usd"]
    warning = project.budget_warning_usd
    if warning is not None and spent >= warning:
        log_event(session, project_id, "BUDGET_WARNING",
                  f"Estimated API cost is ${spent:.2f}, above the ${warning:.2f} warning threshold.",
                  dedupe_key=f"budget:{project_id}:{warning}")
    return project.budget_limit_usd is None or spent < project.budget_limit_usd
