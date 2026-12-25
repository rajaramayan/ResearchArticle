"""SMTP email delivery over TLS."""
from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage
from email.utils import make_msgid

from notifications.notification_preferences import Connection
from notifications.telegram_service import DeliveryError


def send_email(connection: Connection, subject: str, body: str) -> None:
    if not connection.ready("email"):
        raise DeliveryError("Email is not configured.", permanent=True)
    message = EmailMessage()
    message["Subject"] = " ".join(subject.split())
    message["From"] = connection.smtp_sender or connection.smtp_username
    message["To"] = connection.notification_email
    message["Message-ID"] = make_msgid(domain="researchagent.local")
    message.set_content(body)
    context = ssl.create_default_context()
    try:
        if connection.smtp_security == "ssl":
            server = smtplib.SMTP_SSL(connection.smtp_host, connection.smtp_port, timeout=30, context=context)
        else:
            server = smtplib.SMTP(connection.smtp_host, connection.smtp_port, timeout=30)
        with server:
            if connection.smtp_security != "ssl":
                server.starttls(context=context)
            if connection.smtp_username and connection.smtp_password:
                server.login(connection.smtp_username, connection.smtp_password)
            server.send_message(message)
    except smtplib.SMTPAuthenticationError:
        raise DeliveryError("The mail server rejected the username or password.", permanent=True) from None
    except smtplib.SMTPRecipientsRefused:
        raise DeliveryError("The mail server refused the recipient address.", permanent=True) from None
    except smtplib.SMTPResponseException as exc:
        raise DeliveryError(f"Mail server error {exc.smtp_code}.", permanent=500 <= exc.smtp_code < 600) from None
    except (smtplib.SMTPException, OSError) as exc:
        raise DeliveryError(f"Mail connection failed ({type(exc).__name__}).") from None
