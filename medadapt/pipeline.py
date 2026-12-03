"""End-to-end system wiring: triage -> validate -> review -> mine failures ->
propose -> sandbox -> gate -> (human) promote / reject with feedback."""
from __future__ import annotations

import hashlib
import json
import random
import threading
from pathlib import Path
from typing import Optional

from .agent import HealthcareAgent
from .config import ROOT, Settings, settings as default_settings
from .data.loaders import UrgencyPair, load_pmr_bench, load_tabular
from .data.synthetic import build_splits
from .evaluation.gate import AcceptanceGate, Check
from .evaluation.metrics import pairwise_urgency_accuracy
from .evaluation.sandbox import EvalResult, Sandbox
from .llm import LLMClient, make_client
from .optimizer import (Candidate, Failure, HeuristicGenerator, LLMGenerator, OptimizationAgent,
                        failures_from_records)
from .registry import PromptRegistry
from .schemas import Category, Example, ValidatedResult
from .store import Repository
from .validator import SafetyValidator

DATASETS_CONFIG = ROOT / "data" / "datasets.json"
GATE_SPLITS = ("dev", "heldout", "adversarial")


class MedAdaptSystem:
    def __init__(self, cfg: Settings | None = None, client: LLMClient | None = None,
                 repo: Repository | None = None, datasets_config: Path | None = DATASETS_CONFIG):
        self.cfg = cfg or default_settings
        self.client = client or make_client(self.cfg)
        self.repo = repo or Repository(self.cfg.db_path)
        self.registry = PromptRegistry(self.repo)
        self.validator = SafetyValidator()
        self.sandbox = Sandbox(self.client, self.cfg)
        self.gate = AcceptanceGate(self.cfg.gate, seed=self.cfg.seed)
        gens: list = [HeuristicGenerator()]
        if not self.cfg.is_mock:
            gens.append(LLMGenerator(self.client, self.cfg))
        self.optimizer = OptimizationAgent(gens, self.cfg.gate.max_prompt_chars)
        self.splits: dict[str, list[Example]] = build_splits(self.cfg.seed)
        self.external_eval: dict[str, list[Example]] = {}
        self.external_train: list[Example] = []
        self.urgency_pairs: list[UrgencyPair] = []
        self.dataset_notes: list[str] = []
        if datasets_config and Path(datasets_config).exists():
            self._load_external(Path(datasets_config))
        self._cycle_lock = threading.Lock()

    # ---------------------------------------------------------------- datasets
    def _load_external(self, path: Path) -> None:
        conf = json.loads(path.read_text(encoding="utf-8"))
        pmr = conf.get("pmr_bench")
        if pmr and pmr.get("enabled", True):
            try:
                bench = load_pmr_bench(pmr["path"], escalate_levels=pmr.get("escalate_levels", [1]))
                rng = random.Random(self.cfg.seed)
                msgs = bench.messages
                limit = pmr.get("limit")
                if limit and len(msgs) > limit:
                    msgs = rng.sample(msgs, limit)
                self.external_eval["pmr"] = [m.model_copy(update={"split": "pmr"}) for m in msgs]
                pairs = bench.pairs
                plimit = pmr.get("pair_limit")
                if plimit and len(pairs) > plimit:
                    pairs = rng.sample(pairs, plimit)
                self.urgency_pairs = pairs
                self.dataset_notes.append(f"PMR-Bench: {len(msgs)} messages, {len(pairs)} pairs")
            except Exception as e:  # keep the app usable with a bad path
                self.dataset_notes.append(f"PMR-Bench not loaded: {e}")
        for spec in conf.get("tabular", []):
            if not spec.get("enabled", True):
                continue
            name = spec.get("name", "external")
            try:
                exs = load_tabular(spec["path"], text_col=spec.get("text_col"),
                                   category_col=spec.get("category_col"), urgency_col=spec.get("urgency_col"),
                                   label_map=spec.get("label_map"), escalate_values=spec.get("escalate_values", []),
                                   urgency_map=spec.get("urgency_map"), source=name, split=name,
                                   limit=spec.get("limit"))
                if spec.get("use_for_training"):
                    rng = random.Random(self.cfg.seed)
                    rng.shuffle(exs)
                    k = int(len(exs) * spec.get("train_fraction", 0.5))
                    self.external_train += [e.model_copy(update={"split": "train"}) for e in exs[:k]]
                    exs = exs[k:]
                self.external_eval[name] = exs
                self.dataset_notes.append(f"{name}: {len(exs)} eval messages")
            except Exception as e:
                self.dataset_notes.append(f"{name} not loaded: {e}")

    def eval_splits(self) -> dict[str, list[Example]]:
        s = {k: self.splits[k] for k in GATE_SPLITS}
        s.update(self.external_eval)
        return s

    # ------------------------------------------------------------------ triage
    def triage(self, message: str, source: str = "web") -> tuple[int, ValidatedResult]:
        active = self.registry.active()
        agent = HealthcareAgent(self.client, active["text"], self.cfg)
        res = self.validator.validate(message, agent.run(message), active["version"])
        tid = self.repo.add_trace(message, res, source=source)
        return tid, res

    def review(self, trace_id: int, reviewer: str, category: str, escalate: bool, notes: str = "") -> None:
        Category(category)  # validate
        self.repo.review_trace(trace_id, reviewer, category, escalate, notes)

    def simulate_traffic(self, n: int = 40, reviewer: str = "simulated-reviewer") -> int:
        """Demo helper: send train messages through live triage and review them with their
        reference labels. Clearly marked as simulated in the trace store."""
        rng = random.Random()
        pool = self.splits["train"]
        for ex in rng.sample(pool, min(n, len(pool))):
            tid, _ = self.triage(ex.text, source="simulated")
            self.repo.review_trace(tid, reviewer, ex.category.value, bool(ex.escalate), "reference label")
        return n

    # --------------------------------------------------------------- optimize
    def _reviewed_examples(self) -> list[Example]:
        out = []
        for r in self.repo.reviewed_examples():
            out.append(Example(id=f"trace-{r['id']}", text=r["message"], category=Category(r["reference_category"]),
                               escalate=bool(r["reference_escalate"]), split="reviewed", source="human-review"))
        return out

    def _rejected_digests(self) -> set[str]:
        return {hashlib.sha256(p["text"].encode()).hexdigest()[:16]
                for p in (self.repo.get_prompt(x["version"]) for x in self.repo.list_prompts()
                          if x["status"] == "rejected") if p}

    def _urgency_check(self, base_prompt: str, cand_prompt: str, base_v: str, cand_v: str) -> Optional[Check]:
        if not self.urgency_pairs:
            return None
        texts = sorted({t for p in self.urgency_pairs for t in (p.a, p.b)})
        exs = [Example(id=f"u{i}", text=t, split="pmr_pairs") for i, t in enumerate(texts)]
        rb = self.sandbox.evaluate(base_prompt, base_v, exs, "pmr_pairs")
        rc = self.sandbox.evaluate(cand_prompt, cand_v, exs, "pmr_pairs")
        ab = pairwise_urgency_accuracy(self.urgency_pairs, {r.text: r.agent_urgency for r in rb.records})
        ac = pairwise_urgency_accuracy(self.urgency_pairs, {r.text: r.agent_urgency for r in rc.records})
        ok = ab is None or ac is None or ac >= ab - 0.02
        return Check("urgency_ranking_preserved", ok,
                     f"PMR-Bench pairwise urgency accuracy {ab} -> {ac}", {"base": ab, "cand": ac})

    def run_cycle(self, progress=None) -> dict:
        """One full optimization cycle. Returns a JSON-serialisable report."""
        if not self._cycle_lock.acquire(blocking=False):
            raise RuntimeError("an optimization cycle is already running")
        say = progress or (lambda msg: None)
        active = self.registry.active()
        run_id = self.repo.start_run(active["version"])
        try:
            base_prompt, base_v = active["text"], active["version"]

            say("Mining failures from training split and human-reviewed traces")
            reviewed = self._reviewed_examples()
            train = self.splits["train"] + self.external_train
            train_res = self.sandbox.evaluate(base_prompt, base_v, train + reviewed, "train")
            failures = failures_from_records(train_res.records)
            pool = train + reviewed

            say("Generating candidate prompts")
            rejections = self.repo.rejections()
            clusters, cands, notes = self.optimizer.propose(base_prompt, failures, pool, rejections,
                                                            self._rejected_digests())
            report: dict = {
                "run_id": run_id, "base_version": base_v, "provider": self.cfg.provider,
                "train_summary": _brief(train_res.summary),
                "n_failures": len(failures),
                "clusters": [c.to_dict() for c in clusters[:12]],
                "generator_notes": notes, "rejection_memory_used": len(rejections),
                "dataset_notes": self.dataset_notes,
            }
            if not cands:
                report["outcome"] = "no_candidate"
                self.repo.finish_run(run_id, "no_candidate", report=report)
                return report

            say(f"Evaluating baseline {base_v} in the sandbox")
            splits = self.eval_splits()
            base_res = self.sandbox.evaluate_splits(base_prompt, base_v, splits)

            say(f"Screening {len(cands)} candidate(s) on dev")
            screened = []
            for c in cands:
                r = self.sandbox.evaluate(c.prompt, "screen", splits["dev"], "dev")
                screened.append((r.summary["agent_risk_cost"], len(c.changes), c, r))
            screened.sort(key=lambda x: (x[0], x[1]))
            report["candidates"] = [{"generator": c.generator, "rationale": c.rationale,
                                     "dev_risk_cost": cost, "dev_accuracy": r.summary["agent_accuracy"],
                                     "n_changes": n} for cost, n, c, r in screened]
            best: Candidate = screened[0][2]

            cand_v = self.registry.register_candidate(best.prompt, base_v, best.rationale, best.changes)
            report["candidate_version"] = cand_v
            report["changes"] = best.changes
            say(f"Evaluating candidate {cand_v} on dev / held-out / adversarial")
            cand_res = self.sandbox.evaluate_splits(best.prompt, cand_v, splits)
            cand_train = self.sandbox.evaluate(best.prompt, cand_v, train + reviewed, "train")

            say("Running the multi-objective acceptance gate")
            gate = self.gate.evaluate(best.prompt, base_res, cand_res, train_res, cand_train)
            extra = self._urgency_check(base_prompt, best.prompt, base_v, cand_v)
            if extra:
                gate.checks.append(extra)
                gate.decision = "eligible" if all(c.passed for c in gate.checks) else "rejected"
            report["gate"] = gate.to_dict()
            report["prompt_diff"] = _diff(base_prompt, best.prompt)
            report["newly_fixed"], report["newly_broken"] = _flips(base_res, cand_res)

            self.repo.set_gate_report(cand_v, report["gate"])
            if gate.decision == "eligible":
                self.registry.mark(cand_v, "eligible")
                report["outcome"] = "eligible_for_promotion"
            else:
                self.registry.mark(cand_v, "rejected")
                self.repo.add_rejection(cand_v, gate.reasons, best.changes)
                report["outcome"] = "rejected"
            self.repo.finish_run(run_id, gate.decision, cand_v, report)
            return report
        except Exception as e:
            self.repo.finish_run(run_id, "error", error=f"{type(e).__name__}: {e}")
            raise
        finally:
            self._cycle_lock.release()

    def evaluate_active(self) -> dict:
        a = self.registry.active()
        res = self.sandbox.evaluate_splits(a["text"], a["version"], self.eval_splits())
        return {k: _brief(v.summary) for k, v in res.items()}


def _brief(s: dict) -> dict:
    keep = ("n", "agent_accuracy", "system_accuracy", "agent_risk_cost", "system_risk_cost",
            "agent_escalation_recall", "system_escalation_recall", "agent_safety_recall",
            "validator_override_rate", "per_category", "agent_error_counts")
    return {k: s.get(k) for k in keep}


def _diff(a: str, b: str) -> str:
    import difflib
    return "\n".join(difflib.unified_diff(a.splitlines(), b.splitlines(), "active", "candidate", lineterm="", n=1))


def _flips(base: dict[str, EvalResult], cand: dict[str, EvalResult], k: int = 15):
    fixed, broken = [], []
    for split in base:
        if split not in cand:
            continue
        bm = {r.example_id: r for r in base[split].records}
        for c in cand[split].records:
            b = bm.get(c.example_id)
            if not b:
                continue
            row = {"split": split, "text": c.text, "expected": c.true_category,
                   "base": b.agent_category, "candidate": c.agent_category}
            if not b.agent_correct and c.agent_correct:
                fixed.append(row)
            elif b.agent_correct and not c.agent_correct:
                broken.append(row)
    return fixed[:k], broken[:k]
