"""Applies numbered SQL migrations in order, each exactly once.

Usage: python -m ae_service.migrate <database_url> [migrations_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

import psycopg


def migrate(database_url: str, migrations_dir: Path) -> list[str]:
    applied: list[str] = []
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        conn.commit()
        done = {r[0] for r in conn.execute("SELECT name FROM schema_migrations").fetchall()}
        for path in sorted(migrations_dir.glob("[0-9][0-9][0-9][0-9]_*.sql")):
            if path.name in done:
                continue
            with conn.transaction():
                conn.execute(path.read_text("utf-8").encode())
                conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
            applied.append(path.name)
    return applied


if __name__ == "__main__":
    url = sys.argv[1]
    folder = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("migrations")
    for name in migrate(url, folder):
        print(f"applied {name}")
