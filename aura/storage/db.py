import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from aura.config import DB_PATH


class BrainDatabase:
    """Thread-safe SQLite store shared across AURA's persistent brain subsystems."""

    def __init__(self, path: str = DB_PATH):
        self.path = path
        self._lock = threading.RLock()
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    appraisal TEXT NOT NULL,
                    importance REAL NOT NULL,
                    valence REAL NOT NULL DEFAULT 0.0,
                    arousal REAL NOT NULL DEFAULT 0.1,
                    embedding TEXT,
                    recall_count INTEGER NOT NULL DEFAULT 0,
                    last_recalled_ts REAL,
                    consolidated INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            # Migrate older prototype databases cleanly if new columns are missing.
            existing_cols = {
                row["name"] for row in cur.execute("PRAGMA table_info(episodes)").fetchall()
            }
            migrations = {
                "valence": "ALTER TABLE episodes ADD COLUMN valence REAL NOT NULL DEFAULT 0.0",
                "arousal": "ALTER TABLE episodes ADD COLUMN arousal REAL NOT NULL DEFAULT 0.1",
                "embedding": "ALTER TABLE episodes ADD COLUMN embedding TEXT",
                "recall_count": "ALTER TABLE episodes ADD COLUMN recall_count INTEGER NOT NULL DEFAULT 0",
                "last_recalled_ts": "ALTER TABLE episodes ADD COLUMN last_recalled_ts REAL",
                "consolidated": "ALTER TABLE episodes ADD COLUMN consolidated INTEGER NOT NULL DEFAULT 0",
            }
            for col, sql in migrations.items():
                if col not in existing_cols:
                    cur.execute(sql)

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    category TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.6,
                    source_episode_id INTEGER,
                    embedding TEXT,
                    reinforcement_count INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_ts REAL NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS thought_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    kind TEXT NOT NULL,
                    content TEXT NOT NULL,
                    salience REAL NOT NULL DEFAULT 0.5,
                    consumed INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._conn.commit()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur.lastrowid

    def executemany(self, sql: str, seq_params: list[tuple[Any, ...]]) -> None:
        with self._lock:
            self._conn.executemany(sql, seq_params)
            self._conn.commit()

    def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def get_state(self, key: str, default: Any = None) -> Any:
        row = self.fetchone("SELECT value FROM kv_state WHERE key = ?", (key,))
        if not row:
            return default
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return default

    def set_state(self, key: str, value: Any) -> None:
        payload = json.dumps(value)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO kv_state(key, value, updated_ts)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_ts = excluded.updated_ts
                """,
                (key, payload, time.time()),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

