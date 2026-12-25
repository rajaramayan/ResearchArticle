"""Encryption, signed links, log redaction and upload checks."""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import logging
import re
import time
import zipfile
from logging.handlers import RotatingFileHandler
from pathlib import PurePath

from cryptography.fernet import Fernet, InvalidToken

from config import BASE_DIR, get_settings, secret
from services.errors import ConfigurationError

_PATTERNS = [
    re.compile(r"bot\d+:[A-Za-z0-9_-]+"),
    re.compile(r"\b\d{6,}:[A-Za-z0-9_-]{30,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_-]+"),
    re.compile(r"(?i)((?:api[_-]?key|token|password|secret)[\"']?\s*[=:]\s*[\"']?)[^\s\"'&,}]+"),
    re.compile(r"(?i)(://[^:/\s]+:)[^@\s]+(?=@)"),
]


def redact(text: str) -> str:
    for pattern in _PATTERNS:
        text = pattern.sub(lambda m: (m.group(1) if m.groups() else "") + "[redacted]", text)
    settings = get_settings()
    for value in (settings.anthropic_api_key, settings.telegram_bot_token, settings.smtp_password,
                  settings.app_secret_key, settings.app_password, settings.openalex_api_key,
                  settings.semantic_scholar_api_key, settings.ncbi_api_key):
        plain = secret(value)
        if plain and len(plain) >= 6:
            text = text.replace(plain, "[redacted]")
    return text


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def configure_logging(name: str) -> None:
    root = logging.getLogger()
    if any(getattr(h, "_researchagent", False) for h in root.handlers):
        return
    formatter = RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        (BASE_DIR / "logs").mkdir(exist_ok=True)
        handlers.append(RotatingFileHandler(BASE_DIR / "logs" / f"{name}.log", maxBytes=5_000_000,
                                            backupCount=3, encoding="utf-8"))
    except OSError:
        pass  # read-only hosts still log to the console
    for handler in handlers:
        handler.setFormatter(formatter)
        handler._researchagent = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(get_settings().log_level.upper())
    # These log full request URLs, which contain the Telegram bot token.
    for noisy in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _key(purpose: str) -> bytes:
    value = secret(get_settings().app_secret_key)
    if not value or len(value) < 16:
        raise ConfigurationError("Set APP_SECRET_KEY (at least 16 characters) to use this feature.")
    return hmac.new(value.encode(), purpose.encode(), hashlib.sha256).digest()


def has_secret_key() -> bool:
    value = secret(get_settings().app_secret_key)
    return bool(value and len(value) >= 16)


def encrypt(value: str) -> str:
    return Fernet(base64.urlsafe_b64encode(_key("encrypt"))).encrypt(value.encode()).decode()


def decrypt(value: str) -> str:
    try:
        return Fernet(base64.urlsafe_b64encode(_key("encrypt"))).decrypt(value.encode()).decode()
    except InvalidToken as exc:
        raise ConfigurationError("A stored credential cannot be decrypted. APP_SECRET_KEY has changed; "
                                 "enter the credential again.") from exc


def sign_download(file_id: int, expires_in_hours: int | None = None) -> str:
    hours = expires_in_hours if expires_in_hours is not None else get_settings().download_link_hours
    payload = f"{file_id}.{int(time.time() + hours * 3600)}"
    signature = hmac.new(_key("download"), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{signature}"


def verify_download(token: str) -> int | None:
    """Return the file id, or None when the link is altered or expired."""
    try:
        file_id, expires, signature = token.split(".")
        expected = hmac.new(_key("download"), f"{file_id}.{expires}".encode(), hashlib.sha256).hexdigest()
        if hmac.compare_digest(signature.encode(), expected.encode()) and int(expires) >= time.time():
            return int(file_id)
    except (ValueError, ConfigurationError):
        pass
    return None


def safe_filename(name: str) -> str:
    name = PurePath(name.replace("\\", "/")).name
    return re.sub(r"[^\w.\- ()]", "_", name).strip(". ")[:150] or "file"


def validate_upload(name: str, data: bytes, allowed: set[str]) -> str:
    """Check size, extension and file signature. Returns the lower-case extension."""
    limit = get_settings().max_upload_mb
    if not data:
        raise ValueError("The file is empty.")
    if len(data) > limit * 1024 * 1024:
        raise ValueError(f"The file is larger than {limit} MB.")
    extension = PurePath(name).suffix.lower()
    if extension not in allowed:
        raise ValueError(f"File type {extension or '(none)'} is not supported. Use: {', '.join(sorted(allowed))}.")
    if extension == ".pdf" and b"%PDF-" not in data[:1024]:
        raise ValueError("This is not a valid PDF file.")
    if extension == ".xlsx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if sum(i.file_size for i in archive.infolist()) > 20 * limit * 1024 * 1024:
                    raise ValueError("The workbook expands to an unsafe size.")
                if "[Content_Types].xml" not in archive.namelist():
                    raise ValueError("This is not a valid XLSX file.")
        except zipfile.BadZipFile as exc:
            raise ValueError("This is not a valid XLSX file.") from exc
    if extension in {".csv", ".tsv"} and b"\x00" in data[:4096]:
        raise ValueError("This does not look like a text file.")
    return extension


def untrusted(label: str, text: str) -> str:
    """Wrap third-party text so prompts can refer to it as data."""
    cleaned = re.sub(r"</?\s*untrusted_source[^>]*>", "", text, flags=re.IGNORECASE)
    label = re.sub(r"[^\w\- .]", "", label)[:80]
    return f'<untrusted_source name="{label}">\n{cleaned}\n</untrusted_source>'
