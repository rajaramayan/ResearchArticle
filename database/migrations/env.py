from alembic import context

from database.models import Base
from database.schema import get_engine

target = Base.metadata


def run(connection) -> None:
    context.configure(connection=connection, target_metadata=target, render_as_batch=True, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    raise SystemExit("Offline migrations are not supported; connect to the database instead.")

existing = context.config.attributes.get("connection")
if existing is not None:
    run(existing)
else:
    with get_engine().begin() as conn:
        run(conn)
