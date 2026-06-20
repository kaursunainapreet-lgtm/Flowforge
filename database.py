"""
database.py — FlowForge persistent memory layer
Uses SQLite via Python's built-in sqlite3. Zero extra dependencies.
DB file: flowforge_memory.db (auto-created next to this file)
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import Optional

DB_PATH = os.path.join(os.path.dirname(__file__), "flowforge_memory.db")


# ─────────────────────────────────────────────
#  CONNECTION HELPER
# ─────────────────────────────────────────────
def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row          # dict-like row access
    conn.execute("PRAGMA journal_mode=WAL")  # safe concurrent reads
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# ─────────────────────────────────────────────
#  SCHEMA — runs once on first import
# ─────────────────────────────────────────────
def init_db() -> None:
    """Create tables if they don't already exist."""
    with _get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            task        TEXT    NOT NULL,
            pipeline    TEXT    NOT NULL DEFAULT 'standard',
            research    TEXT    NOT NULL DEFAULT '',
            analysis    TEXT    NOT NULL DEFAULT '',
            domain_insight TEXT NOT NULL DEFAULT '',
            summary     TEXT    NOT NULL DEFAULT '',
            output      TEXT    NOT NULL DEFAULT '',
            created_at  TEXT    NOT NULL
        );

        CREATE TABLE IF NOT EXISTS run_obs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id          INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            total_time_s    REAL    NOT NULL DEFAULT 0,
            total_tokens    INTEGER NOT NULL DEFAULT 0,
            tokens_in       INTEGER NOT NULL DEFAULT 0,
            tokens_out      INTEGER NOT NULL DEFAULT 0,
            cost_usd        REAL    NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS agent_steps (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id      INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            agent_name  TEXT    NOT NULL,
            time_s      REAL    NOT NULL DEFAULT 0,
            tokens_in   INTEGER NOT NULL DEFAULT 0,
            tokens_out  INTEGER NOT NULL DEFAULT 0,
            cost_usd    REAL    NOT NULL DEFAULT 0,
            step_order  INTEGER NOT NULL DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_steps_run ON agent_steps(run_id);
        """)


# ─────────────────────────────────────────────
#  WRITE — save a completed run
# ─────────────────────────────────────────────
def save_run(
    task: str,
    pipeline: str,
    research: str,
    analysis: str,
    domain_insight: str,
    summary: str,
    output: str,
    obs_agents: list[str],
    obs_times: list[float],
    obs_tokens_in: list[int],
    obs_tokens_out: list[int],
    cost_usd: float,
) -> int:
    """
    Persist one pipeline run.
    Returns the new run's integer ID.
    """
    created_at = datetime.now().strftime("%d %b %Y, %I:%M %p")
    total_time   = round(sum(obs_times), 2)
    total_tok_in = sum(obs_tokens_in)
    total_tok_out= sum(obs_tokens_out)
    total_tokens = total_tok_in + total_tok_out

    with _get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO runs
                (task, pipeline, research, analysis, domain_insight, summary, output, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (task, pipeline, research, analysis, domain_insight, summary, output, created_at),
        )
        run_id = cur.lastrowid

        conn.execute(
            """
            INSERT INTO run_obs
                (run_id, total_time_s, total_tokens, tokens_in, tokens_out, cost_usd)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, total_time, total_tokens, total_tok_in, total_tok_out, cost_usd),
        )

        for i, (agent, t, ti, to) in enumerate(
            zip(obs_agents, obs_times, obs_tokens_in, obs_tokens_out)
        ):
            agent_cost = (ti / 1_000_000) * 0.05 + (to / 1_000_000) * 0.08
            conn.execute(
                """
                INSERT INTO agent_steps
                    (run_id, agent_name, time_s, tokens_in, tokens_out, cost_usd, step_order)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, agent, round(t, 2), ti, to, round(agent_cost, 6), i),
            )

    return run_id


# ─────────────────────────────────────────────
#  READ — fetch all runs for sidebar
# ─────────────────────────────────────────────
def load_all_runs(limit: int = 50) -> list[dict]:
    """
    Return runs newest-first, with aggregated obs stats joined in.
    Each row is a plain dict matching the shape the UI expects.
    """
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT
                r.id,
                r.task,
                r.pipeline,
                r.research,
                r.analysis,
                r.domain_insight,
                r.summary,
                r.output,
                r.created_at,
                o.total_time_s,
                o.total_tokens,
                o.tokens_in,
                o.tokens_out,
                o.cost_usd
            FROM runs r
            LEFT JOIN run_obs o ON o.run_id = r.id
            ORDER BY r.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [dict(row) for row in rows]


# ─────────────────────────────────────────────
#  READ — fetch agent steps for one run
# ─────────────────────────────────────────────
def load_agent_steps(run_id: int) -> list[dict]:
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT agent_name, time_s, tokens_in, tokens_out, cost_usd
            FROM agent_steps
            WHERE run_id = ?
            ORDER BY step_order ASC
            """,
            (run_id,),
        ).fetchall()
    return [dict(row) for row in rows]


# ─────────────────────────────────────────────
#  READ — last N runs for agent memory context
# ─────────────────────────────────────────────
def load_recent_for_context(n: int = 3) -> list[dict]:
    """Lightweight fetch — only fields agents actually need."""
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT task, research, output
            FROM runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (n,),
        ).fetchall()
    return [dict(row) for row in rows]


# ─────────────────────────────────────────────
#  DELETE — single run or all
# ─────────────────────────────────────────────
def delete_run(run_id: int) -> None:
    with _get_conn() as conn:
        conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))


def delete_all_runs() -> None:
    with _get_conn() as conn:
        conn.execute("DELETE FROM runs")
        conn.execute("DELETE FROM sqlite_sequence WHERE name='runs'")


# ─────────────────────────────────────────────
#  STATS — lifetime summary for sidebar footer
# ─────────────────────────────────────────────
def lifetime_stats() -> dict:
    with _get_conn() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*)            AS total_runs,
                SUM(o.total_tokens) AS total_tokens,
                SUM(o.cost_usd)     AS total_cost,
                SUM(o.total_time_s) AS total_time
            FROM runs r
            LEFT JOIN run_obs o ON o.run_id = r.id
            """
        ).fetchone()
    return dict(row) if row else {}


# ─── Auto-init on import ───
init_db()