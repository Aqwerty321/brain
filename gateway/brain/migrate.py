"""Apply brain/migrations/*.sql in order (idempotent; tracked in brain.schema_migrations)."""
from __future__ import annotations

from pathlib import Path

from .db import connect

MIGRATIONS = Path(__file__).parent / "migrations"


def migrate(verbose: bool = True) -> list[str]:
    applied = []
    with connect(autocommit=True) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS brain.schema_migrations (name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())")
        done = {r[0] for r in conn.execute("SELECT name FROM brain.schema_migrations")}
        for f in sorted(MIGRATIONS.glob("*.sql")):
            if f.name in done:
                continue
            with conn.transaction():
                conn.execute(f.read_text())
                conn.execute("INSERT INTO brain.schema_migrations(name) VALUES (%s)", (f.name,))
            applied.append(f.name)
            if verbose:
                print("applied", f.name)
    return applied


if __name__ == "__main__":
    migrate()
