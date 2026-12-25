"""Telegram Bot API delivery."""
from __future__ import annotations

import httpx

from notifications.notification_preferences import Connection


class DeliveryError(Exception):
    def __init__(self, message: str, permanent: bool = False, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.permanent, self.retry_after = permanent, retry_after


def send_telegram(connection: Connection, subject: str, body: str, client: httpx.Client | None = None) -> None:
    if not connection.ready("telegram"):
        raise DeliveryError("Telegram is not configured.", permanent=True)
    text = f"{subject}\n\n{body}"
    if len(text) > 4000:
        text = text[:3950].rsplit("\n", 1)[0] + "\n… (shortened, see the dashboard)"
    url = f"https://api.telegram.org/bot{connection.telegram_bot_token}/sendMessage"
    payload = {"chat_id": connection.telegram_chat_id, "text": text, "link_preview_options": {"is_disabled": True}}
    try:
        response = client.post(url, json=payload) if client else httpx.post(url, json=payload, timeout=20)
    except httpx.HTTPError as exc:
        # The exception text can contain the URL and therefore the token.
        raise DeliveryError(f"Telegram connection failed ({type(exc).__name__}).") from None
    if response.status_code == 200:
        return
    try:
        answer = response.json()
    except ValueError:
        answer = {}
    raise DeliveryError(
        f"Telegram error {response.status_code}: {answer.get('description', 'no description')}",
        permanent=response.status_code in (400, 401, 403, 404),
        retry_after=(answer.get("parameters") or {}).get("retry_after"))
