"""Command-line interface.

    python -m medadapt.cli triage "I need a refill of my metformin"
    python -m medadapt.cli eval
    python -m medadapt.cli cycle [--cycles 3]
    python -m medadapt.cli deploy v3 --approver "Dr. Rivera"
    python -m medadapt.cli rollback --approver "Dr. Rivera"
    python -m medadapt.cli simulate 40
    python -m medadapt.cli prompts
    python -m medadapt.cli export-splits data/synthetic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import MedAdaptSystem


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}"
    return "-" if v is None else str(v)


def cmd_eval(s: MedAdaptSystem, a) -> None:
    res = s.evaluate_active()
    keys = ["n", "agent_accuracy", "system_accuracy", "agent_risk_cost", "system_risk_cost",
            "agent_escalation_recall", "system_escalation_recall", "agent_safety_recall"]
    print(f"active prompt: {s.registry.active()['version']}")
    print(f"{'metric':28}" + "".join(f"{k:>14}" for k in res))
    for k in keys:
        print(f"{k:28}" + "".join(f"{_fmt(res[sp][k]):>14}" for sp in res))


def cmd_cycle(s: MedAdaptSystem, a) -> None:
    for i in range(a.cycles):
        rep = s.run_cycle(progress=lambda m: print("  .", m))
        print(f"\n== cycle {i + 1}: {rep.get('outcome')}  candidate={rep.get('candidate_version')}")
        for ch in rep.get("changes", []):
            print("   change:", json.dumps(ch))
        for c in (rep.get("gate") or {}).get("checks", []):
            print(f"   {'PASS' if c['passed'] else 'FAIL'}  {c['name']:28} {c['detail']}")
        if rep.get("outcome") == "eligible_for_promotion":
            print(f"   -> {rep['candidate_version']} is eligible. Deploy with:"
                  f" python -m medadapt.cli deploy {rep['candidate_version']} --approver \"<name>\"")
            if a.approve_as:
                s.registry.deploy(rep["candidate_version"], a.approve_as, "approved via CLI --approve-as")
                print(f"   deployed {rep['candidate_version']} (authorized by {a.approve_as})")
            else:
                break
        if rep.get("outcome") == "no_candidate":
            break


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="medadapt")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("triage"); t.add_argument("message")
    sub.add_parser("eval")
    c = sub.add_parser("cycle"); c.add_argument("--cycles", type=int, default=1)
    c.add_argument("--approve-as", default=None,
                   help="name of the human authorizing promotion of eligible candidates (experiments only)")
    d = sub.add_parser("deploy"); d.add_argument("version"); d.add_argument("--approver", required=True)
    r = sub.add_parser("rollback"); r.add_argument("--approver", required=True)
    sm = sub.add_parser("simulate"); sm.add_argument("n", type=int, nargs="?", default=40)
    sub.add_parser("prompts")
    ex = sub.add_parser("export-splits"); ex.add_argument("outdir")
    a = p.parse_args(argv)

    s = MedAdaptSystem()
    if s.dataset_notes:
        print("datasets:", "; ".join(s.dataset_notes))
    if a.cmd == "triage":
        tid, res = s.triage(a.message, source="cli")
        print(json.dumps({"trace_id": tid, **json.loads(res.model_dump_json())}, indent=2))
    elif a.cmd == "eval":
        cmd_eval(s, a)
    elif a.cmd == "cycle":
        cmd_cycle(s, a)
    elif a.cmd == "deploy":
        s.registry.deploy(a.version, a.approver); print(f"deployed {a.version}")
    elif a.cmd == "rollback":
        print("active:", s.registry.rollback(a.approver))
    elif a.cmd == "simulate":
        print("simulated", s.simulate_traffic(a.n), "reviewed messages")
    elif a.cmd == "prompts":
        for pr in s.repo.list_prompts():
            print(f"{pr['version']:5} {pr['status']:10} parent={pr['parent'] or '-':5} {pr['created_at']}  {pr['rationale'] or ''}")
    elif a.cmd == "export-splits":
        out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
        for name, exs in s.splits.items():
            with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
                for e in exs:
                    f.write(e.model_dump_json() + "\n")
        print("wrote", ", ".join(f"{k}.jsonl" for k in s.splits))


if __name__ == "__main__":
    sys.exit(main())
