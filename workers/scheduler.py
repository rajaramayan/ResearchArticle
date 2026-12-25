"""Background loops inside the worker: notification delivery and daily summaries.

Schedules are calculated from the database on every pass, so they survive restarts without a stored timer.
"""
from __future__ import annotations

import logging
import threading
from typing import Callable

from config import get_settings
from monitoring.daily_summary import run_due_summaries
from notifications.delivery_tracker import deliver_pending

log = logging.getLogger(__name__)


def _loop(name: str, action: Callable[[], object], interval: float, stop: threading.Event) -> threading.Thread:
    def run() -> None:
        while not stop.is_set():
            try:
                action()
            except Exception:
                log.exception("%s failed and will be tried again", name)
            stop.wait(interval)

    thread = threading.Thread(target=run, name=name, daemon=True)
    thread.start()
    return thread


def start_background_loops(stop: threading.Event) -> list[threading.Thread]:
    settings = get_settings()
    return [_loop("notification delivery", deliver_pending, settings.delivery_interval_seconds, stop),
            _loop("daily summaries", run_due_summaries, settings.scheduler_interval_seconds, stop)]
