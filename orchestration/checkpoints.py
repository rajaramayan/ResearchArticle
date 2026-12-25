"""Persistent LangGraph checkpoints in SQLite or PostgreSQL."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

from langgraph.checkpoint.base import BaseCheckpointSaver

from config import get_settings


@contextmanager
def open_checkpointer() -> Iterator[BaseCheckpointSaver]:
    settings = get_settings()
    if settings.is_sqlite:
        from langgraph.checkpoint.sqlite import SqliteSaver

        Path(settings.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(settings.checkpoint_path, timeout=30, check_same_thread=False)
        try:
            saver = SqliteSaver(connection)
            saver.setup()
            yield saver
        finally:
            connection.close()
    else:
        from langgraph.checkpoint.postgres import PostgresSaver

        with PostgresSaver.from_conn_string(settings.database_url.replace("+psycopg", "", 1)) as saver:
            saver.setup()
            yield saver


def delete_threads(run_ids: Iterable[str]) -> None:
    run_ids = list(run_ids)
    if run_ids:
        with open_checkpointer() as saver:
            for run_id in run_ids:
                saver.delete_thread(run_id)
