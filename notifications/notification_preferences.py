"""Preferences and connection settings. Values saved in the interface override environment settings."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy.orm import Session

from config import get_settings, secret
from database.models import NotificationPreference
from services.database_service import get_preferences
from services.security import decrypt, encrypt

PLAIN_KEYS = {"telegram_chat_id", "smtp_host", "smtp_port", "smtp_username", "smtp_security", "smtp_sender",
              "notification_email"}
SECRET_KEYS = {"telegram_bot_token", "smtp_password"}
CHANNELS = ("telegram", "email")


@dataclass(frozen=True)
class Connection:
    telegram_bot_token: str | None = field(default=None, repr=False)
    telegram_chat_id: str | None = None
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: str | None = field(default=None, repr=False)
    smtp_security: str = "starttls"
    smtp_sender: str | None = None
    notification_email: str | None = None

    def ready(self, channel: str) -> bool:
        if channel == "telegram":
            return bool(self.telegram_bot_token and self.telegram_chat_id)
        return bool(self.smtp_host and self.notification_email and (self.smtp_sender or self.smtp_username))


def load_connection(session: Session, user_id: int) -> Connection:
    settings, stored = get_settings(), get_preferences(session, user_id).connection or {}
    values = {}
    for key in PLAIN_KEYS | SECRET_KEYS:
        if stored.get(key):
            values[key] = decrypt(stored[key]) if key in SECRET_KEYS else stored[key]
        else:
            fallback = getattr(settings, key)
            values[key] = secret(fallback) if key in SECRET_KEYS else fallback
    values["smtp_port"] = int(values["smtp_port"] or 587)
    return Connection(**values)


def save_connection(session: Session, user_id: int, **values: str | int | None) -> None:
    """Empty values are ignored, so a form never wipes a credential it did not show."""
    unknown = set(values) - PLAIN_KEYS - SECRET_KEYS
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    if values.get("smtp_security") not in (None, "", "starttls", "ssl"):
        raise ValueError("Connection security must be starttls or ssl.")
    for key in ("smtp_sender", "notification_email"):
        if values.get(key) and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", str(values[key])):
            raise ValueError(f"{values[key]} is not a valid email address.")
    preferences = get_preferences(session, user_id)
    stored = dict(preferences.connection or {})
    for key, value in values.items():
        if value not in (None, ""):
            stored[key] = encrypt(str(value)) if key in SECRET_KEYS else value
    preferences.connection = stored


def clear_connection(session: Session, user_id: int) -> None:
    get_preferences(session, user_id).connection = {}


def set_schedule(preferences: NotificationPreference, daily_time: str, timezone: str) -> None:
    if not re.fullmatch(r"\d{2}:\d{2}", daily_time):
        raise ValueError("Time must look like 20:00.")
    time.fromisoformat(daily_time)
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"Unknown timezone {timezone}.") from exc
    preferences.daily_time, preferences.timezone = daily_time, timezone
