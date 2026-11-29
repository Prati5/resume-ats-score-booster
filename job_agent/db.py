"""SQLite persistence for job deduplication and application event logging."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional, Union

ApplicationLogStatus = Literal["prepared", "approved", "rejected", "submitted", "failed"]


def make_job_key(company: str, job_id: str) -> str:
    """Return a stable SHA-256 key for a company and its external job identifier."""
    normalized_company = company.strip().casefold()
    normalized_job_id = job_id.strip()
    if not normalized_company or not normalized_job_id:
        raise ValueError("company and job_id must be non-empty")
    key_material = json.dumps(
        [normalized_company, normalized_job_id],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(key_material.encode("utf-8")).hexdigest()


class JobDatabase:
    """Thread-safe SQLite store for processed jobs and application status events.

    The connection is owned by this instance. Use ``close()`` when its lifecycle
    ends, or use the instance as a context manager.
    """

    def __init__(self, path: Union[str, Path] = "job_agent.sqlite3") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
            self.path = str(Path(self.path).expanduser())
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        if self.path != ":memory:":
            self._connection.execute("PRAGMA journal_mode = WAL")
        self._initialize()

    def _initialize(self) -> None:
        with self._lock, self._connection:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_key TEXT PRIMARY KEY,
                    company TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    processed_at TEXT
                );
                CREATE TABLE IF NOT EXISTS application_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_key TEXT NOT NULL REFERENCES jobs(job_key),
                    status TEXT NOT NULL CHECK (
                        status IN ('prepared', 'approved', 'rejected', 'submitted', 'failed')
                    ),
                    match_score INTEGER CHECK (
                        match_score IS NULL OR (match_score >= 0 AND match_score <= 100)
                    ),
                    detail TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_application_log_job_key
                    ON application_log(job_key);
                """
            )

    def is_processed(self, company: str, job_id: str) -> bool:
        key = make_job_key(company, job_id)
        with self._lock:
            row = self._connection.execute(
                "SELECT processed_at FROM jobs WHERE job_key = ?",
                (key,),
            ).fetchone()
        return row is not None and row["processed_at"] is not None

    def mark_processed(
        self,
        company: str,
        job_id: str,
        processed_at: Optional[datetime] = None,
    ) -> None:
        key = make_job_key(company, job_id)
        timestamp = (processed_at or datetime.now(timezone.utc)).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO jobs (job_key, company, job_id, processed_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(job_key) DO UPDATE SET processed_at = excluded.processed_at
                """,
                (key, company.strip(), job_id.strip(), timestamp),
            )

    def log_application(
        self,
        company: str,
        job_id: str,
        status: ApplicationLogStatus,
        match_score: Optional[int] = None,
        detail: Optional[str] = None,
        created_at: Optional[datetime] = None,
    ) -> int:
        if status not in {"prepared", "approved", "rejected", "submitted", "failed"}:
            raise ValueError(f"unsupported application status: {status}")
        if match_score is not None and not 0 <= match_score <= 100:
            raise ValueError("match_score must be between 0 and 100")

        key = make_job_key(company, job_id)
        timestamp = (created_at or datetime.now(timezone.utc)).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO jobs (job_key, company, job_id)
                VALUES (?, ?, ?)
                ON CONFLICT(job_key) DO NOTHING
                """,
                (key, company.strip(), job_id.strip()),
            )
            cursor = self._connection.execute(
                """
                INSERT INTO application_log
                    (job_key, status, match_score, detail, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, status, match_score, detail, timestamp),
            )
            return int(cursor.lastrowid)

    def get_application_log(self, company: str, job_id: str) -> list[dict[str, object]]:
        key = make_job_key(company, job_id)
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT id, status, match_score, detail, created_at
                FROM application_log
                WHERE job_key = ?
                ORDER BY id
                """,
                (key,),
            ).fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> JobDatabase:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()
