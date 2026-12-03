"""SQLite-backed trace & failure repository, prompt registry, and run history."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .schemas import ValidatedResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS prompt_versions (
    version TEXT PRIMARY KEY,
    parent TEXT,
    text TEXT NOT NULL,
    status TEXT NOT NULL,            -- active | candidate | eligible | rejected | retired
    created_at TEXT NOT NULL,
    rationale TEXT,
    changes TEXT,                    -- JSON list of edits the optimizer made
    gate_report TEXT,                -- JSON
    authorized_by TEXT,
    authorized_at TEXT
);
CREATE TABLE IF NOT EXISTS deployments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version TEXT NOT NULL,
    action TEXT NOT NULL,            -- deploy | rollback | seed
    actor TEXT,
    note TEXT,
    at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    message TEXT NOT NULL,
    prompt_version TEXT,
    raw_json TEXT,
    final_json TEXT NOT NULL,
    violations TEXT,
    overridden INTEGER,
    source TEXT,
    example_id TEXT,
    review_status TEXT NOT NULL DEFAULT 'pending',   -- pending | approved | corrected
    reference_category TEXT,
    reference_escalate INTEGER,
    reviewer TEXT,
    review_notes TEXT,
    reviewed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_traces_status ON traces(review_status);
CREATE TABLE IF NOT EXISTS optimization_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,            -- running | eligible | rejected | no_candidate | error
    base_version TEXT,
    candidate_version TEXT,
    report TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS rejections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    candidate_version TEXT,
    reasons TEXT,                    -- JSON list of failed gate checks
    changes TEXT                     -- JSON list of edits that were rejected
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Repository:
    def __init__(self, path: Path | str):
        path = Path(path)
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ------------------------------------------------------------------ helpers
    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur

    def _all(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def _one(self, sql: str, args: tuple = ()) -> Optional[dict]:
        with self._lock:
            r = self.conn.execute(sql, args).fetchone()
            return dict(r) if r else None

    # ------------------------------------------------------------ prompt registry
    def add_prompt(self, version: str, text: str, status: str, parent: str | None = None,
                   rationale: str = "", changes: list | None = None) -> None:
        self._exec("INSERT INTO prompt_versions (version,parent,text,status,created_at,rationale,changes) "
                   "VALUES (?,?,?,?,?,?,?)",
                   (version, parent, text, status, now(), rationale, json.dumps(changes or [])))

    def get_prompt(self, version: str) -> Optional[dict]:
        return self._one("SELECT * FROM prompt_versions WHERE version=?", (version,))

    def list_prompts(self) -> list[dict]:
        return self._all("SELECT version,parent,status,created_at,rationale,changes,authorized_by,authorized_at "
                         "FROM prompt_versions ORDER BY created_at, rowid")

    def set_prompt_status(self, version: str, status: str) -> None:
        self._exec("UPDATE prompt_versions SET status=? WHERE version=?", (status, version))

    def set_gate_report(self, version: str, report: dict) -> None:
        self._exec("UPDATE prompt_versions SET gate_report=? WHERE version=?", (json.dumps(report), version))

    def authorize(self, version: str, actor: str) -> None:
        self._exec("UPDATE prompt_versions SET authorized_by=?, authorized_at=? WHERE version=?",
                   (actor, now(), version))

    def active_prompt(self) -> Optional[dict]:
        return self._one("SELECT * FROM prompt_versions WHERE status='active'")

    def log_deployment(self, version: str, action: str, actor: str, note: str = "") -> None:
        self._exec("INSERT INTO deployments (version,action,actor,note,at) VALUES (?,?,?,?,?)",
                   (version, action, actor, note, now()))

    def deployments(self) -> list[dict]:
        return self._all("SELECT * FROM deployments ORDER BY id")

    def next_version(self) -> str:
        n = self._one("SELECT COUNT(*) AS n FROM prompt_versions")["n"]
        return f"v{n + 1}"

    # ------------------------------------------------------------------- traces
    def add_trace(self, message: str, result: ValidatedResult, source: str = "web",
                  example_id: str | None = None, reference_category: str | None = None,
                  reference_escalate: bool | None = None, review_status: str = "pending") -> int:
        cur = self._exec(
            "INSERT INTO traces (created_at,message,prompt_version,raw_json,final_json,violations,overridden,"
            "source,example_id,review_status,reference_category,reference_escalate) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (now(), message, result.prompt_version,
             result.raw.model_dump_json() if result.raw else None,
             result.final.model_dump_json(), json.dumps(result.violations), int(result.overridden),
             source, example_id, review_status, reference_category,
             None if reference_escalate is None else int(reference_escalate)))
        return int(cur.lastrowid)

    def review_trace(self, trace_id: int, reviewer: str, category: str, escalate: bool,
                     notes: str = "") -> None:
        t = self.get_trace(trace_id)
        if not t:
            raise KeyError(trace_id)
        final = json.loads(t["final_json"])
        status = "approved" if (final["category"] == category and bool(final["escalate"]) == escalate) else "corrected"
        self._exec("UPDATE traces SET review_status=?, reference_category=?, reference_escalate=?, reviewer=?, "
                   "review_notes=?, reviewed_at=? WHERE id=?",
                   (status, category, int(escalate), reviewer, notes, now(), trace_id))

    def get_trace(self, trace_id: int) -> Optional[dict]:
        return self._one("SELECT * FROM traces WHERE id=?", (trace_id,))

    def traces(self, status: str | None = None, limit: int = 200) -> list[dict]:
        if status:
            return self._all("SELECT * FROM traces WHERE review_status=? ORDER BY id DESC LIMIT ?", (status, limit))
        return self._all("SELECT * FROM traces ORDER BY id DESC LIMIT ?", (limit,))

    def failures(self, limit: int = 1000) -> list[dict]:
        """Reviewed traces where the agent's *raw* output disagrees with the reference label."""
        rows = self._all("SELECT * FROM traces WHERE review_status IN ('approved','corrected') "
                         "AND reference_category IS NOT NULL ORDER BY id DESC LIMIT ?", (limit,))
        out = []
        for r in rows:
            raw = json.loads(r["raw_json"]) if r["raw_json"] else None
            pred = raw["category"] if raw else None
            if pred != r["reference_category"]:
                r["agent_category"] = pred
                out.append(r)
        return out

    def reviewed_examples(self) -> list[dict]:
        return self._all("SELECT id,message,reference_category,reference_escalate FROM traces "
                         "WHERE review_status IN ('approved','corrected') AND reference_category IS NOT NULL")

    # --------------------------------------------------------- optimization runs
    def start_run(self, base_version: str) -> int:
        return int(self._exec("INSERT INTO optimization_runs (created_at,status,base_version) VALUES (?,?,?)",
                              (now(), "running", base_version)).lastrowid)

    def finish_run(self, run_id: int, status: str, candidate_version: str | None = None,
                   report: dict | None = None, error: str | None = None) -> None:
        self._exec("UPDATE optimization_runs SET finished_at=?, status=?, candidate_version=?, report=?, error=? "
                   "WHERE id=?", (now(), status, candidate_version, json.dumps(report) if report else None,
                                  error, run_id))

    def runs(self, limit: int = 50) -> list[dict]:
        return self._all("SELECT id,created_at,finished_at,status,base_version,candidate_version,error "
                         "FROM optimization_runs ORDER BY id DESC LIMIT ?", (limit,))

    def get_run(self, run_id: int) -> Optional[dict]:
        r = self._one("SELECT * FROM optimization_runs WHERE id=?", (run_id,))
        if r and r.get("report"):
            r["report"] = json.loads(r["report"])
        return r

    # --------------------------------------------------------------- rejections
    def add_rejection(self, candidate_version: str, reasons: list[str], changes: list[Any]) -> None:
        self._exec("INSERT INTO rejections (created_at,candidate_version,reasons,changes) VALUES (?,?,?,?)",
                   (now(), candidate_version, json.dumps(reasons), json.dumps(changes)))

    def rejections(self, limit: int = 20) -> list[dict]:
        rows = self._all("SELECT * FROM rejections ORDER BY id DESC LIMIT ?", (limit,))
        for r in rows:
            r["reasons"] = json.loads(r["reasons"] or "[]")
            r["changes"] = json.loads(r["changes"] or "[]")
        return rows
