"""Sends outbox rows with independent retries for each channel."""
from __future__ import annotations

import logging
from datetime import timedelta
from typing import Callable

from sqlalchemy import select, update

from database.models import NotificationDelivery, utcnow
from database.schema import session_scope
from notifications.email_service import send_email
from notifications.notification_preferences import Connection, load_connection
from notifications.telegram_service import DeliveryError, send_telegram
from services.errors import ConfigurationError
from services.security import redact

log = logging.getLogger(__name__)
MAX_ATTEMPTS = 6
STALE_AFTER = timedelta(minutes=5)
Sender = Callable[[Connection, str, str], None]
SENDERS: dict[str, Sender] = {"telegram": send_telegram, "email": send_email}


def backoff(attempt: int) -> timedelta:
    return timedelta(seconds=min(30 * 2 ** (attempt - 1), 3600))


def recover_stale() -> None:
    """Rows left in `sending` by a crash. Daily summaries are never repeated; other messages are."""
    limit = utcnow() - STALE_AFTER
    stale = (NotificationDelivery.status == "sending", NotificationDelivery.next_attempt_at < limit)
    with session_scope() as session:
        session.execute(update(NotificationDelivery).where(*stale, NotificationDelivery.category == "daily_summary")
                        .values(status="unknown", last_error="The worker stopped while sending."))
        session.execute(update(NotificationDelivery).where(*stale).values(status="pending"))


def deliver_pending(senders: dict[str, Sender] | None = None, limit: int = 20) -> int:
    """Send due messages. Returns how many were delivered."""
    senders = senders or SENDERS
    recover_stale()
    with session_scope() as session:
        due = session.scalars(select(NotificationDelivery.id).where(
            NotificationDelivery.status == "pending", NotificationDelivery.next_attempt_at <= utcnow())
            .order_by(NotificationDelivery.id).limit(limit)).all()
    return sum(_deliver(delivery_id, senders) for delivery_id in due)


def _deliver(delivery_id: int, senders: dict[str, Sender]) -> bool:
    with session_scope() as session:
        claimed = session.execute(update(NotificationDelivery).where(
            NotificationDelivery.id == delivery_id, NotificationDelivery.status == "pending")
            .values(status="sending", attempts=NotificationDelivery.attempts + 1, next_attempt_at=utcnow()))
        if claimed.rowcount != 1:
            return False
        row = session.get(NotificationDelivery, delivery_id, populate_existing=True)
        channel, subject, body, attempts, user_id = row.channel, row.subject, row.body, row.attempts, row.user_id

    values: dict = {"status": "sent", "last_error": ""}
    try:
        with session_scope() as session:
            connection = load_connection(session, user_id)
        if not connection.ready(channel):
            values = {"status": "not_configured", "last_error": f"{channel} has no connection settings."}
        else:
            senders[channel](connection, subject, body)
            values["sent_at"] = utcnow()
    except ConfigurationError as exc:
        values = {"status": "failed", "last_error": str(exc)}
    except DeliveryError as exc:
        values = _failure(exc, attempts, exc.permanent, exc.retry_after)
    except Exception as exc:  # one bad message must not stop the others
        log.exception("Unexpected delivery error")
        values = _failure(exc, attempts, False, None)
    with session_scope() as session:
        session.execute(update(NotificationDelivery).where(NotificationDelivery.id == delivery_id).values(**values))
    return values["status"] == "sent"


def _failure(exc: Exception, attempts: int, permanent: bool, retry_after: float | None) -> dict:
    error = redact(str(exc))[:1000]
    log.warning("Notification delivery failed: %s", error)
    if permanent or attempts >= MAX_ATTEMPTS:
        return {"status": "failed", "last_error": error}
    delay = max(backoff(attempts), timedelta(seconds=retry_after or 0))
    return {"status": "pending", "last_error": error, "next_attempt_at": utcnow() + delay}


def retry_failed(delivery_id: int) -> None:
    """Manual retry from the settings page."""
    with session_scope() as session:
        session.execute(update(NotificationDelivery).where(
            NotificationDelivery.id == delivery_id, NotificationDelivery.status.in_(["failed", "not_configured"]))
            .values(status="pending", attempts=0, next_attempt_at=utcnow()))
