"""SQLite storage for assessment sessions, recorded tasks and metrics."""

import json
import secrets
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id           TEXT PRIMARY KEY,
    started_at   TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS tasks (
    id            INTEGER PRIMARY KEY,
    session_id    TEXT NOT NULL REFERENCES sessions(id),
    task_id       TEXT NOT NULL,
    source        TEXT NOT NULL CHECK (source IN ('mic', 'upload')),
    original_path TEXT NOT NULL,
    wav_path      TEXT NOT NULL,
    duration_s    REAL,
    transcript    TEXT,
    model         TEXT,
    details       TEXT,
    recorded_at   TEXT NOT NULL,
    UNIQUE (session_id, task_id)
);

CREATE TABLE IF NOT EXISTS metrics (
    id         INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    task_id    TEXT NOT NULL,
    name       TEXT NOT NULL,
    value      REAL NOT NULL,
    unit       TEXT,
    created_at TEXT NOT NULL
);

-- Interview mode: one row per interview. id is also a sessions row, so the answers stored
-- by the pipeline in tasks/metrics keep their foreign keys. question_ids lists the questions
-- answered so far (used to avoid repeats); report is the metrics JSON payload.
CREATE TABLE IF NOT EXISTS interviews (
    id           TEXT PRIMARY KEY REFERENCES sessions(id),
    persona_id   TEXT NOT NULL,
    level        TEXT NOT NULL,
    mixed        INTEGER NOT NULL DEFAULT 0,
    settings     TEXT,
    question_ids TEXT NOT NULL DEFAULT '[]',
    started_at   TEXT NOT NULL,
    completed_at TEXT,
    report       TEXT
);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def connect(path: Path | None = None) -> sqlite3.Connection:
    """Open the database, creating the file and tables if needed."""
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    _upgrade(conn)
    return conn


# Columns added to `tasks` after the first release, in the order they were introduced.
ADDED_TASK_COLUMNS = {"transcript": "TEXT", "model": "TEXT", "details": "TEXT"}


def _upgrade(conn: sqlite3.Connection) -> None:
    """Add columns introduced after a database was first created."""
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(tasks)")}
    with conn:
        for name, sql_type in ADDED_TASK_COLUMNS.items():
            if name not in columns:
                conn.execute(f"ALTER TABLE tasks ADD COLUMN {name} {sql_type}")


def new_session_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def create_session(conn: sqlite3.Connection) -> str:
    session_id = new_session_id()
    with conn:
        conn.execute("INSERT INTO sessions (id, started_at) VALUES (?, ?)", (session_id, _now()))
    return session_id


def record_task(
    conn: sqlite3.Connection,
    session_id: str,
    task_id: str,
    source: str,
    original_path: Path,
    wav_path: Path,
    duration_s: float | None,
    transcript: str | None = None,
    model: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Store a recorded task, replacing any earlier take of the same task in this session.

    details (fillers, pace windows, reference comparison) is stored as JSON.
    """
    with conn:
        conn.execute(
            """
            INSERT INTO tasks (
                session_id, task_id, source, original_path, wav_path, duration_s,
                transcript, model, details, recorded_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (session_id, task_id) DO UPDATE SET
                source = excluded.source,
                original_path = excluded.original_path,
                wav_path = excluded.wav_path,
                duration_s = excluded.duration_s,
                transcript = excluded.transcript,
                model = excluded.model,
                details = excluded.details,
                recorded_at = excluded.recorded_at
            """,
            (
                session_id,
                task_id,
                source,
                str(original_path),
                str(wav_path),
                duration_s,
                transcript,
                model,
                None if details is None else json.dumps(details),
                _now(),
            ),
        )


def replace_metrics(
    conn: sqlite3.Connection,
    session_id: str,
    task_id: str,
    metrics: dict[str, tuple[float, str | None]],
) -> None:
    """Replace all metrics for one task with {name: (value, unit)}."""
    now = _now()
    with conn:
        conn.execute(
            "DELETE FROM metrics WHERE session_id = ? AND task_id = ?", (session_id, task_id)
        )
        conn.executemany(
            "INSERT INTO metrics (session_id, task_id, name, value, unit, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            [
                (session_id, task_id, name, value, unit, now)
                for name, (value, unit) in metrics.items()
            ],
        )


def add_metric(
    conn: sqlite3.Connection,
    session_id: str,
    task_id: str,
    name: str,
    value: float,
    unit: str | None = None,
) -> None:
    with conn:
        conn.execute(
            "INSERT INTO metrics (session_id, task_id, name, value, unit, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, task_id, name, value, unit, _now()),
        )


def get_session_tasks(conn: sqlite3.Connection, session_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM tasks WHERE session_id = ? ORDER BY recorded_at", (session_id,)
    ).fetchall()


def complete_session(conn: sqlite3.Connection, session_id: str) -> None:
    with conn:
        conn.execute("UPDATE sessions SET completed_at = ? WHERE id = ?", (_now(), session_id))


def create_interview(
    conn: sqlite3.Connection,
    persona_id: str,
    level: str,
    mixed: bool,
    settings: dict[str, Any],
) -> str:
    """Start an interview (and its session row); returns the id."""
    interview_id = create_session(conn)
    with conn:
        conn.execute(
            "INSERT INTO interviews (id, persona_id, level, mixed, settings, started_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (interview_id, persona_id, level, int(mixed), json.dumps(settings), _now()),
        )
    return interview_id


def update_interview(
    conn: sqlite3.Connection,
    interview_id: str,
    *,
    question_ids: list[str] | None = None,
    report: dict[str, Any] | None = None,
    completed: bool = False,
) -> None:
    with conn:
        if question_ids is not None:
            conn.execute(
                "UPDATE interviews SET question_ids = ? WHERE id = ?",
                (json.dumps(question_ids), interview_id),
            )
        if report is not None:
            conn.execute(
                "UPDATE interviews SET report = ? WHERE id = ?", (json.dumps(report), interview_id)
            )
        if completed:
            now = _now()
            conn.execute("UPDATE interviews SET completed_at = ? WHERE id = ?", (now, interview_id))
            conn.execute("UPDATE sessions SET completed_at = ? WHERE id = ?", (now, interview_id))


def recent_interview_question_ids(
    conn: sqlite3.Connection, n: int = 3, exclude: str | None = None
) -> list[list[str]]:
    """Questions answered in the last n interviews that got at least one answer, newest first."""
    rows = conn.execute(
        "SELECT id, question_ids FROM interviews WHERE question_ids != '[]'"
        " ORDER BY started_at DESC, rowid DESC"
    ).fetchall()
    return [json.loads(row["question_ids"]) for row in rows if row["id"] != exclude][:n]


def interview_reports(conn: sqlite3.Connection, exclude: str | None = None) -> list[dict[str, Any]]:
    """Saved interview reports (metrics JSON payloads), oldest first."""
    rows = conn.execute(
        "SELECT id, report FROM interviews WHERE report IS NOT NULL ORDER BY started_at, rowid"
    ).fetchall()
    return [json.loads(row["report"]) for row in rows if row["id"] != exclude]


def recent_interviews(conn: sqlite3.Connection, limit: int = 10) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM interviews ORDER BY started_at DESC, rowid DESC LIMIT ?", (limit,)
    ).fetchall()
