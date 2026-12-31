"""Crée et alimente la base SQLite `data/devops_projects.db` à partir de `schema_and_seed.sql`.

Usage :
    python database/init_db.py
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config


def init_database(db_path: Path = config.SQL_DB_PATH, schema_path: Path = config.SQL_SCHEMA_PATH) -> Path:
    """Initialise la base SQLite avec le schéma et les données de démonstration."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    sql_script = schema_path.read_text(encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        conn.executescript(sql_script)
        conn.commit()
    return db_path


def get_database_summary(db_path: Path = config.SQL_DB_PATH) -> dict[str, int]:
    """Retourne le nombre d'enregistrements par table."""
    uri = f"file:{db_path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        cur = conn.cursor()
        return {
            table: cur.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("teams", "services", "incidents")
        }


if __name__ == "__main__":
    path = init_database()
    counts = get_database_summary(path)
    print(f"Base SQLite initialisée avec succès : {path}")
    for table, n in counts.items():
        print(f"  - {table}: {n} lignes")
