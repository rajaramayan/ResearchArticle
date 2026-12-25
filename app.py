"""ResearchAgent AI: Streamlit entry point. Run with: streamlit run app.py"""
from __future__ import annotations

import hmac
import time

import streamlit as st

from config import get_settings, load_streamlit_secrets, secret

st.set_page_config(page_title="ResearchAgent AI", page_icon=":material/science:", layout="wide")
load_streamlit_secrets()

from database.schema import session_scope, upgrade_database  # noqa: E402  (secrets must be loaded first)
from services.security import configure_logging, verify_download  # noqa: E402


@st.cache_resource
def prepare() -> None:
    configure_logging("app")
    upgrade_database()


def signed_download() -> None:
    """Files linked from notifications. The signature is the permission, so no password is needed."""
    from database.models import StoredFile

    file_id = verify_download(st.query_params["download"])
    st.title("Download")
    with session_scope() as session:
        stored = session.get(StoredFile, file_id) if file_id else None
        if stored is None or stored.category != "export":
            st.error("This link is not valid or has expired. Open the Final Export page to download the file.")
        else:
            st.download_button(f"Download {stored.name}", stored.data, stored.name, stored.mime, type="primary")


def signed_in() -> bool:
    settings = get_settings()
    password = secret(settings.app_password)
    if not password:
        # Without a password, the server must accept connections from this computer only.
        if settings.is_sqlite and st.config.get_option("server.address") in ("localhost", "127.0.0.1"):
            return True
        st.error("Set APP_PASSWORD, or start the application for this computer only: streamlit run app.py --server.address localhost")
        return False
    if st.session_state.get("signed_in"):
        return True
    st.title("ResearchAgent AI")
    with st.form("sign_in"):
        entered = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            if hmac.compare_digest(entered.encode(), password.encode()):
                st.session_state["signed_in"] = True
                st.rerun()
            time.sleep(1.5)
            st.error("That password is not correct.")
    return False


def main() -> None:
    from views import (
        analysis, common, dashboard, export, humanization, literature, manuscript, methodology, monitoring, notifications,
        project, research_gap, review, revision,
    )

    page = lambda module, title, icon, name, **k: st.Page(module.render, title=title, icon=f":material/{icon}:", url_path=name, **k)  # noqa: E731
    navigation = st.navigation({
        "Overview": [page(dashboard, "Dashboard", "dashboard", "dashboard", default=True), page(project, "Projects", "folder", "projects"),
                     page(monitoring, "Monitoring", "monitoring", "monitoring")],
        "Research": [page(literature, "Literature", "menu_book", "literature"), page(research_gap, "Gaps and Objectives", "target", "gaps"),
                     page(methodology, "Methodology", "schema", "methodology"), page(analysis, "Data Analysis", "analytics", "analysis")],
        "Manuscript": [page(manuscript, "Writing", "edit_document", "manuscript"), page(review, "Peer Review", "rate_review", "review"),
                       page(revision, "Revision", "compare", "revision"), page(humanization, "Language Refinement", "spellcheck", "humanization"),
                       page(export, "Final Export", "download", "export")],
        "Settings": [page(notifications, "Notifications", "notifications", "notifications")],
    })
    common.project_selector()
    navigation.run()


prepare()
if "download" in st.query_params:
    signed_download()
elif signed_in():
    main()
