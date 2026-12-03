"""FastAPI web application for MedAdapt AI.

Run:  uvicorn app.main:app --reload
"""
from __future__ import annotations

import json
import threading
import traceback
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from medadapt.config import settings
from medadapt.optimizer import Failure, cluster_failures
from medadapt.pipeline import MedAdaptSystem
from medadapt.registry import RegistryError
from medadapt.schemas import Category

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="MedAdapt AI", version="0.1.0",
              description="Preclinical research prototype. Not for clinical use.")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_system: Optional[MedAdaptSystem] = None
_sys_lock = threading.Lock()


def system() -> MedAdaptSystem:
    global _system
    with _sys_lock:
        if _system is None:
            _system = MedAdaptSystem(settings)
        return _system


# ------------------------------------------------------------------- job state
class _Job:
    def __init__(self):
        self.running = False
        self.log: list[str] = []
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.lock = threading.Lock()


JOB = _Job()


# ------------------------------------------------------------------ models
class TriageIn(BaseModel):
    message: str = Field(min_length=1, max_length=5000)


class ReviewIn(BaseModel):
    reviewer: str = Field(min_length=1)
    category: str
    escalate: bool
    notes: str = ""


class DeployIn(BaseModel):
    approver: str = Field(min_length=1)
    note: str = ""


class SimulateIn(BaseModel):
    n: int = Field(default=40, ge=1, le=500)


# ------------------------------------------------------------------ routes
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    s = system()
    active = s.registry.active()
    pending = len(s.repo.traces("pending", limit=10000))
    return {
        "provider": settings.provider, "agent_model": None if settings.is_mock else settings.agent_model,
        "active_version": active["version"], "pending_reviews": pending,
        "failures": len(s.repo.failures()), "categories": Category.values(),
        "splits": {k: len(v) for k, v in s.splits.items()},
        "external": {k: len(v) for k, v in s.external_eval.items()},
        "urgency_pairs": len(s.urgency_pairs), "dataset_notes": s.dataset_notes,
        "job_running": JOB.running,
    }


@app.post("/api/triage")
def triage(body: TriageIn):
    tid, res = system().triage(body.message, source="web")
    return {"trace_id": tid, **json.loads(res.model_dump_json())}


@app.get("/api/traces")
def traces(status: Optional[str] = None, limit: int = 100):
    rows = system().repo.traces(status, limit)
    for r in rows:
        r["final"] = json.loads(r.pop("final_json"))
        r["raw"] = json.loads(r.pop("raw_json")) if r.get("raw_json") else None
        r["violations"] = json.loads(r["violations"] or "[]")
    return rows


@app.post("/api/review/{trace_id}")
def review(trace_id: int, body: ReviewIn):
    try:
        system().review(trace_id, body.reviewer, body.category, body.escalate, body.notes)
    except KeyError:
        raise HTTPException(404, "trace not found")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@app.post("/api/simulate")
def simulate(body: SimulateIn):
    if JOB.running:
        raise HTTPException(409, "an optimization cycle is running")
    n = system().simulate_traffic(body.n)
    return {"simulated": n}


@app.get("/api/failures")
def failures():
    rows = system().repo.failures()
    fs = [Failure(r["message"], r["reference_category"], r.get("agent_category"), "reviewed", "human-review")
          for r in rows]
    return {"count": len(rows), "clusters": [c.to_dict(k=6) for c in cluster_failures(fs)]}


@app.get("/api/prompts")
def prompts():
    rows = system().repo.list_prompts()
    for r in rows:
        r["changes"] = json.loads(r["changes"] or "[]")
    return {"prompts": rows, "deployments": system().repo.deployments()}


@app.get("/api/prompts/{version}")
def prompt(version: str):
    p = system().repo.get_prompt(version)
    if not p:
        raise HTTPException(404, "unknown version")
    p["changes"] = json.loads(p["changes"] or "[]")
    p["gate_report"] = json.loads(p["gate_report"]) if p.get("gate_report") else None
    return p


@app.post("/api/prompts/{version}/deploy")
def deploy(version: str, body: DeployIn):
    try:
        system().registry.deploy(version, body.approver, body.note)
    except RegistryError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "active": version}


@app.post("/api/prompts/rollback")
def rollback(body: DeployIn):
    try:
        v = system().registry.rollback(body.approver, body.note)
    except RegistryError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "active": v}


def _run_job():
    try:
        JOB.result = system().run_cycle(progress=lambda m: JOB.log.append(m))
        JOB.log.append(f"Finished: {JOB.result.get('outcome')}")
    except Exception as e:
        JOB.error = f"{type(e).__name__}: {e}"
        JOB.log.append("Error: " + JOB.error)
        traceback.print_exc()
    finally:
        JOB.running = False


@app.post("/api/optimize")
def optimize():
    with JOB.lock:
        if JOB.running:
            raise HTTPException(409, "already running")
        JOB.running, JOB.log, JOB.result, JOB.error = True, [], None, None
        threading.Thread(target=_run_job, daemon=True).start()
    return {"started": True}


@app.get("/api/optimize/status")
def optimize_status():
    return {"running": JOB.running, "log": JOB.log, "result": JOB.result, "error": JOB.error}


@app.get("/api/runs")
def runs():
    return system().repo.runs()


@app.get("/api/runs/{run_id}")
def run(run_id: int):
    r = system().repo.get_run(run_id)
    if not r:
        raise HTTPException(404, "unknown run")
    return r


@app.get("/api/evaluate")
def evaluate():
    if JOB.running:
        raise HTTPException(409, "an optimization cycle is running")
    return system().evaluate_active()
