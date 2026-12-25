"""Page 12: Notification settings."""
from zoneinfo import available_timezones

import streamlit as st
from sqlalchemy import select

from database.models import NotificationDelivery
from database.schema import session_scope
from notifications.delivery_tracker import retry_failed
from notifications.email_service import send_email
from notifications.notification_preferences import clear_connection, load_connection, save_connection, set_schedule
from notifications.telegram_service import DeliveryError, send_telegram
from views import common
from services.database_service import default_user, get_preferences
from services.errors import ConfigurationError
from services.security import has_secret_key

ALERTS = {"individual_agent_completion": "Each agent completion", "milestone_alerts": "Milestones", "approval_alerts": "Approval requests",
          "error_alerts": "Errors and budget warnings", "final_completion_alerts": "Project completion", "daily_summary": "Daily progress summary"}


def render() -> None:
    st.title("Notification Settings")
    with session_scope() as session:
        user_id = default_user(session).id
        p = get_preferences(session, user_id)
        try:
            connection = load_connection(session, user_id)
        except ConfigurationError as exc:
            st.error(str(exc))
            if st.button("Remove saved connection settings"):
                clear_connection(session, user_id)
                session.commit()
                st.rerun()
            return
        history = list(session.scalars(select(NotificationDelivery).order_by(NotificationDelivery.id.desc()).limit(100)))
    preferences, telegram, email, log = st.tabs(["Preferences", "Telegram", "Email", "Delivery history"])
    with preferences, st.form("preferences"):
        left, right = st.columns(2)
        values = {"telegram": left.toggle("Telegram", p.telegram), "email": right.toggle("Email", p.email)}
        st.markdown("**Send me**")
        left, right = st.columns(2)
        for i, (key, label) in enumerate(ALERTS.items()):
            values[key] = (left, right)[i % 2].checkbox(label, getattr(p, key))
        st.markdown("**Daily summary**")
        left, right = st.columns(2)
        hour = left.text_input("Time (24-hour)", p.daily_time)
        zones = sorted(available_timezones())
        zone = right.selectbox("Timezone", zones, zones.index(p.timezone))
        values["daily_telegram"] = left.checkbox("Daily summary by Telegram", p.daily_telegram)
        values["daily_email"] = right.checkbox("Daily summary by email", p.daily_email)
        if st.form_submit_button("Save preferences", type="primary"):
            with common.show_errors():
                with session_scope() as session:
                    row = get_preferences(session, user_id)
                    set_schedule(row, hour, zone)
                    for key, value in values.items():
                        setattr(row, key, value)
                common.timezone.clear()
                common.done("Preferences saved.")
    secure = has_secret_key()
    with telegram:
        st.markdown(f"Status: {':green-badge[Ready]' if connection.ready('telegram') else ':gray-badge[Not configured]'}")
        st.caption("Create a bot with @BotFather, send it any message, then enter its token and your chat ID.")
        with st.form("telegram"):
            token = st.text_input("Bot token", type="password", placeholder="Saved" if connection.telegram_bot_token else "", disabled=not secure)
            chat = st.text_input("Chat ID", connection.telegram_chat_id or "")
            if st.form_submit_button("Save Telegram settings"):
                save(user_id, telegram_bot_token=token, telegram_chat_id=chat.strip())
        test("telegram", send_telegram, connection)
    with email:
        st.markdown(f"Status: {':green-badge[Ready]' if connection.ready('email') else ':gray-badge[Not configured]'}")
        with st.form("email"):
            left, right = st.columns(2)
            host = left.text_input("SMTP server", connection.smtp_host or "", placeholder="smtp.example.com")
            port = right.number_input("Port", 1, 65535, connection.smtp_port)
            username = left.text_input("Username", connection.smtp_username or "")
            password = right.text_input("Password or app password", type="password", placeholder="Saved" if connection.smtp_password else "", disabled=not secure)
            sender = left.text_input("Sender email", connection.smtp_sender or "")
            recipient = right.text_input("Send notifications to", connection.notification_email or "")
            security = st.radio("Connection security", ["starttls", "ssl"], ["starttls", "ssl"].index(connection.smtp_security), horizontal=True,
                                format_func={"starttls": "STARTTLS (usually port 587)", "ssl": "SSL/TLS (usually port 465)"}.get)
            if st.form_submit_button("Save email settings"):
                save(user_id, smtp_host=host.strip(), smtp_port=int(port), smtp_username=username.strip(), smtp_password=password, smtp_sender=sender.strip(),
                     notification_email=recipient.strip(), smtp_security=security)
        test("email", send_email, connection)
    if not secure:
        st.info("To save tokens and passwords here, set APP_SECRET_KEY first. They are stored encrypted. You can also set them as environment variables.")
    with log:
        st.dataframe([{"Time": common.when(n.sent_at or n.created_at), "Channel": n.channel, "Subject": n.subject, "Project": n.project_id,
                       "Status": common.STATUS[n.status][0], "Attempts": n.attempts, "Error": n.last_error} for n in history], hide_index=True, width="stretch")
        failed = {n.id: n for n in history if n.status in ("failed", "not_configured")}
        if failed:
            chosen = st.selectbox("Unsent message", list(failed), format_func=lambda i: f"{failed[i].channel}: {failed[i].subject} ({common.when(failed[i].created_at)})")
            if st.button("Send again"):
                retry_failed(chosen)
                common.done("The message was queued again.")


def save(user_id: int, **values) -> None:
    with common.show_errors():
        with session_scope() as session:
            save_connection(session, user_id, **values)
        common.done("Settings saved.")


def test(channel: str, send, connection) -> None:
    if st.button("Send test message", key=f"test{channel}", disabled=not connection.ready(channel)):
        try:
            with st.spinner("Sending"):
                send(connection, "ResearchAgent AI: Test message", "Your notifications are working.")
            st.success("The test message was sent.")
        except DeliveryError as exc:
            st.error(str(exc))
