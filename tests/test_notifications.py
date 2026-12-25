"""Telegram, email, outbox, retries and daily summaries (test areas 14 to 18)."""
import smtplib
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from tests.conftest import all_rows
from database.models import DailySummary, ExecutionEvent, NotificationDelivery, NotificationPreference, Project, utcnow
from database.schema import session_scope
from monitoring.daily_summary import last_scheduled, run_due_summaries
from monitoring.event_logger import log_event
from monitoring.progress_tracker import reset_stages, set_stage, snapshot
from notifications import delivery_tracker, email_service
from notifications.notification_preferences import Connection, load_connection, save_connection, set_schedule
from notifications.telegram_service import DeliveryError, send_telegram

TOKEN = "123456:ABCdefGHIjklMNOpqrSTUvwxYZ0123456789"
READY = Connection(TOKEN, "42", "smtp.test", 587, "user", "pass", "starttls", "a@test.org", "b@test.org")


@pytest.fixture
def configured(project):
    with session_scope() as session:
        save_connection(session, 1, telegram_bot_token=TOKEN, telegram_chat_id="42", smtp_host="smtp.test", smtp_username="user", smtp_password="pass",
                        smtp_sender="a@test.org", notification_email="b@test.org")
    return project


def emit(project, kind="MILESTONE_COMPLETED", **k):
    with session_scope() as session:
        log_event(session, project, kind, "Something happened", **k)


def telegram_client(status, body):
    return httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(status, json=body)))


def test_telegram_success_errors_and_token_safety():
    send_telegram(READY, "Hi", "x" * 9000, telegram_client(200, {"ok": True}))
    with pytest.raises(DeliveryError) as limited:
        send_telegram(READY, "Hi", "Body", telegram_client(429, {"description": "Too many", "parameters": {"retry_after": 9}}))
    assert limited.value.retry_after == 9 and not limited.value.permanent

    def broken(request):
        raise httpx.ConnectError(f"failed for {request.url}")

    with pytest.raises(DeliveryError) as failed:
        send_telegram(READY, "Hi", "Body", httpx.Client(transport=httpx.MockTransport(broken)))
    assert TOKEN not in str(failed.value) and TOKEN not in repr(READY)


def test_email_uses_tls_and_reports_login_failure(monkeypatch):
    steps = []

    class Server:
        def __init__(self, *a, **k): steps.append("connect")
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def starttls(self, context): steps.append("tls" if context.check_hostname else "insecure")
        def login(self, user, password): steps.append("login")
        def send_message(self, message): steps.append(message["Subject"])

    monkeypatch.setattr(email_service.smtplib, "SMTP", Server)
    email_service.send_email(READY, "Subject\nBcc: x@y.z", "Body")
    assert steps == ["connect", "tls", "login", "Subject Bcc: x@y.z"]

    def refuse(self, user, password):
        raise smtplib.SMTPAuthenticationError(535, b"no")

    monkeypatch.setattr(Server, "login", refuse)
    with pytest.raises(DeliveryError) as error:
        email_service.send_email(READY, "S", "B")
    assert error.value.permanent


def test_channels_fail_independently_and_retry(configured):
    sent = []

    def fail(connection, subject, body):
        raise DeliveryError("down")

    emit(configured)
    senders = {"telegram": fail, "email": lambda c, s, b: sent.append(b)}
    assert delivery_tracker.deliver_pending(senders) == 1 and len(sent) == 1
    row = all_rows(NotificationDelivery, channel="telegram")[0]
    assert row.status == "pending" and row.next_attempt_at > utcnow() + timedelta(seconds=20)
    assert delivery_tracker.deliver_pending(senders) == 0  # waits for the backoff
    for _ in range(6):
        with session_scope() as session:
            session.query(NotificationDelivery).filter_by(channel="telegram").one().next_attempt_at = utcnow()
        delivery_tracker.deliver_pending(senders)
    assert all_rows(NotificationDelivery, channel="telegram")[0].status == "failed" and len(sent) == 1
    delivery_tracker.retry_failed(row.id)
    assert delivery_tracker.deliver_pending({"telegram": lambda *a: None}) == 1
    assert [delivery_tracker.backoff(n).seconds for n in (1, 2, 3)] == [30, 60, 120]


def test_duplicate_events_send_once_and_preferences_apply(configured):
    for _ in range(3):
        emit(configured, dedupe_key="same")
    assert len(all_rows(ExecutionEvent)) == 1 and len(all_rows(NotificationDelivery)) == 2
    with session_scope() as session:
        p = session.get(NotificationPreference, 1)
        p.milestone_alerts, p.email = False, False
    emit(configured)
    emit(configured, "APPROVAL_REQUIRED")
    assert [d.channel for d in all_rows(NotificationDelivery)][2:] == ["telegram"]


def test_unconfigured_channel_is_reported(project):
    emit(project)
    delivery_tracker.deliver_pending()
    assert {d.status for d in all_rows(NotificationDelivery)} == {"not_configured"}


def test_credentials_are_encrypted_and_not_wiped(configured):
    with session_scope() as session:
        stored = session.get(NotificationPreference, 1).connection
        assert TOKEN not in str(stored)
        save_connection(session, 1, telegram_bot_token="", telegram_chat_id="77")
        connection = load_connection(session, 1)
    assert connection.telegram_bot_token == TOKEN and connection.telegram_chat_id == "77"


def test_interrupted_delivery(configured):
    """After a crash, ordinary messages are sent again but a daily summary is not."""
    emit(configured)
    with session_scope() as session:
        rows = session.query(NotificationDelivery).all()
        for row in rows:
            row.status, row.next_attempt_at = "sending", utcnow() - timedelta(minutes=10)
        rows[1].category = "daily_summary"
    delivery_tracker.recover_stale()
    assert sorted(d.status for d in all_rows(NotificationDelivery)) == ["pending", "unknown"]


def at(hour, minute=0, day=25):
    return datetime(2026, 12, day, hour, minute, tzinfo=timezone.utc)


def test_default_schedule_is_8pm_in_nepal():
    # 20:00 in Kathmandu is 14:15 UTC.
    assert last_scheduled(at(14, 14), "20:00", "Asia/Kathmandu")[0] == date(2026, 12, 24)
    day, start, end = last_scheduled(at(14, 15), "20:00", "Asia/Kathmandu")
    assert day == date(2026, 12, 25) and end.astimezone(timezone.utc) == at(14, 15) and end - start == timedelta(days=1)


@pytest.fixture
def active(configured):
    with session_scope() as session:
        project = session.get(Project, configured)
        project.created_at, project.status = at(1, day=24), "running"
        reset_stages(session, configured)
        event = log_event(session, configured, "AGENT_COMPLETED", "12 papers selected", agent="Literature Agent", data={"findings": ["Key paper: X"]})
        event.timestamp = at(9)
        session.query(NotificationDelivery).delete()
    return configured


def test_daily_summary_once_per_period(active):
    assert run_due_summaries(at(14, 10)) == 0  # yesterday's report is too old and today's is not due
    assert run_due_summaries(at(14, 16)) == 1
    assert run_due_summaries(at(14, 17)) == 0 and run_due_summaries(at(18)) == 0
    today = [d for d in all_rows(NotificationDelivery) if d.dedupe_key.endswith("2026-12-25")]
    assert {d.channel for d in today} == {"telegram", "email"}
    assert "Literature Agent: 12 papers selected" in today[0].body and "Key paper: X" in next(d.body for d in today if d.channel == "email")
    assert run_due_summaries(at(14, 16, day=26)) == 1
    assert "No activity was recorded" in all_rows(NotificationDelivery)[-1].body


def test_daily_summary_catches_up_but_not_forever(active):
    assert run_due_summaries(at(23)) == 1  # the worker was offline at 20:00
    assert run_due_summaries(at(6, day=28)) == 0  # more than 12 hours late
    with session_scope() as session:
        set_schedule(session.get(NotificationPreference, 1), "07:30", "Europe/London")
    assert run_due_summaries(at(7, 31, day=29)) == 1
    with pytest.raises(ValueError), session_scope() as session:
        set_schedule(session.get(NotificationPreference, 1), "25:00", "Europe/London")


def test_completed_project_is_reported_once(active):
    with session_scope() as session:
        project = session.get(Project, active)
        project.status, project.completed_at = "completed", at(10)
    run_due_summaries(at(14, 16))
    assert "This project has finished." in all_rows(NotificationDelivery)[-1].body
    assert run_due_summaries(at(14, 16, day=26)) == 0
    assert len(all_rows(DailySummary)) == 1


def test_progress_uses_stage_weights(project):
    with session_scope() as session:
        reset_stages(session, project)
        assert snapshot(session, project)["percent"] == 0
        for stage in ("planning", "literature"):
            set_stage(session, project, stage, "running")
            set_stage(session, project, stage, "completed")
        state = snapshot(session, project)
        assert state["percent"] == 16 and state["eta_seconds"] is None
        set_stage(session, project, "planning", "running")
        assert snapshot(session, project)["percent"] == 0
