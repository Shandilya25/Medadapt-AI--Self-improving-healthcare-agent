"""Adaptive optimization agent: failure clustering + candidate prompt generation.

Two generators share one interface and their candidates compete in the sandbox:

* ``HeuristicGenerator`` - offline. Mines high-precision phrases from failure
  clusters and inserts routing rules ahead of the rule that misfired. Works with
  the MockLLM and is also a useful, cheap baseline next to an LLM optimizer.
* ``LLMGenerator`` - asks an open-weight model to rewrite the prompt from failure
  clusters, the current prompt, and the history of rejected candidates.

Rejection-aware: rules that were part of a rejected candidate (for safety or
regression reasons) are blocklisted, rejected prompt texts are never re-proposed,
and the reasons are fed back to the LLM generator.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from .agent import _extract_json
from .config import Settings, settings as default_settings
from .evaluation.metrics import COSTS, Record
from .llm import LLMClient, LLMError, parse_rules
from .prompts import MANDATORY_CLAUSES, lint_prompt
from .schemas import Category, Example

STOP = set("""a an the i i'm im i've ive me my mine we our you your it its is are was were be been being am
to of in on at for from with and or but if so as by do does did have has had not no can could would should
will just this that these those there here what when where who how why some any all very really still
there's it's i'd i'll i'm don't can't won't isn't about after before again also only even ever over
under into onto than then them they he she his her him its our ours us get gets getting got take takes
taking took make makes making made keep keeps want wants like feel feels feeling felt think thought
know need needs please thanks thank since last past next week weeks day days month months year time
times something someone anything every much many more most few several other another same new old
good bad well back way going come came stop start started change changed noticed account move moved
""".split())

PRIORITY_CATS = {Category.ESCALATE.value, Category.SAFETY.value}


@dataclass
class Failure:
    text: str
    expected: str
    predicted: Optional[str]
    error: str
    source: str = "eval"


@dataclass
class Cluster:
    expected: str
    predicted: Optional[str]
    error: str
    failures: list[Failure]

    @property
    def risk(self) -> float:
        return COSTS.get(self.error, 1.0) * len(self.failures)

    def to_dict(self, k: int = 5) -> dict:
        return {"expected": self.expected, "predicted": self.predicted, "error": self.error,
                "count": len(self.failures), "risk": self.risk,
                "examples": [f.text for f in self.failures[:k]]}


@dataclass
class Candidate:
    prompt: str
    rationale: str
    changes: list[dict] = field(default_factory=list)
    generator: str = ""

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.prompt.encode()).hexdigest()[:16]


# ------------------------------------------------------------------- clustering
def failures_from_records(records: list[Record]) -> list[Failure]:
    out = []
    for r in records:
        if r.agent_error and r.true_category:
            out.append(Failure(r.text, r.true_category, r.agent_category, r.agent_error, r.split))
    return out


def cluster_failures(failures: list[Failure]) -> list[Cluster]:
    groups: dict[tuple, list[Failure]] = defaultdict(list)
    for f in failures:
        groups[(f.expected, f.predicted, f.error)].append(f)
    clusters = [Cluster(e, p, err, fs) for (e, p, err), fs in groups.items()]
    return sorted(clusters, key=lambda c: (-c.risk, -len(c.failures)))


# ---------------------------------------------------------------- rule helpers
_TOKEN_RE = re.compile(r"[a-z][a-z'\-]*")


def _ngrams(text: str, nmax: int = 3) -> set[str]:
    toks = _TOKEN_RE.findall(text.lower())
    grams = set()
    for n in range(1, nmax + 1):
        for i in range(len(toks) - n + 1):
            g = toks[i:i + n]
            if all(t in STOP for t in g) or g[0] in STOP or g[-1] in STOP:
                continue
            if n == 3 and g[1] in STOP:
                continue
            if n == 1 and len(g[0]) < 4:
                continue
            grams.add(" ".join(g))
    return grams


def _has(text: str, phrase: str) -> bool:
    return re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", text.lower()) is not None


RULES_HEADER = "## Routing rules (first matching rule wins)"


def insert_rule(prompt: str, keywords: list[str], category: str, before_category: Optional[str]) -> str:
    """Insert ``- [kw, ...] -> category`` into the routing rules section."""
    lines = prompt.splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.strip() == RULES_HEADER)
    except StopIteration:
        raise ValueError("prompt has no routing rules section")
    rule_idx = [i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("- [")]
    end = rule_idx[-1] + 1 if rule_idx else start + 1
    new = f"- [{', '.join(keywords)}] -> {category}"
    esc_suffix = "-> " + Category.ESCALATE.value
    if category == Category.ESCALATE.value:
        pos = rule_idx[0] if rule_idx else start + 1
    elif category == Category.SAFETY.value:
        # safety rules go right after the escalation block: an emergency always wins
        pos = rule_idx[0] if rule_idx else start + 1
        for i in rule_idx:
            if lines[i].rstrip().endswith(esc_suffix):
                pos = i + 1
            else:
                break
    elif before_category:
        pos = next((i for i in rule_idx if lines[i].rstrip().endswith("-> " + before_category)), end)
    else:
        pos = end
    lines.insert(pos, new)
    return "\n".join(lines) + ("\n" if prompt.endswith("\n") else "")


# ------------------------------------------------------------- heuristic generator
class HeuristicGenerator:
    name = "heuristic"

    def __init__(self, min_precision: float = 0.95, max_keywords: int = 6):
        self.min_precision = min_precision
        self.max_keywords = max_keywords

    def _keywords_for(self, cluster: Cluster, pool: list[Example], existing: set[str],
                      blocked: set[tuple[str, str]], min_cover: int) -> list[str]:
        target = cluster.expected
        texts = [f.text for f in cluster.failures]
        grams_per = [_ngrams(t) for t in texts]
        cand = set().union(*grams_per) - existing
        scored = []
        for g in cand:
            if (g, target) in blocked:
                continue
            cover = sum(g in gs for gs in grams_per)
            if cover < min_cover:
                continue
            hits = [e for e in pool if _has(e.text, g)]
            if len(hits) < 2:          # need support beyond a single message
                continue
            prec = sum(1 for e in hits if e.category and e.category.value == target) / len(hits)
            if prec < self.min_precision:
                continue
            scored.append((cover, prec, -len(g.split()), g))
        scored.sort(reverse=True)
        chosen, covered = [], set()
        for cover, prec, _, g in scored:
            idx = {i for i, gs in enumerate(grams_per) if g in gs}
            if idx - covered:
                chosen.append(g)
                covered |= idx
            if len(chosen) >= self.max_keywords or len(covered) == len(texts):
                break
        return chosen

    def generate(self, prompt: str, clusters: list[Cluster], pool: list[Example],
                 rejections: list[dict]) -> list[Candidate]:
        existing = {k for kws, _ in parse_rules(prompt) for k in kws}
        blocked = set()
        last_reasons = []
        for rj in rejections:
            hard = any(r.startswith(("safety_preserved", "no_new_missed", "no_category_regression",
                                     "adversarial")) for r in rj["reasons"])
            if hard:
                for ch in rj["changes"]:
                    for kw in ch.get("keywords", []):
                        blocked.add((kw, ch.get("category")))
            last_reasons.extend(rj["reasons"])
        insufficient = any(r.startswith(("significant_improvement", "generalization")) for r in last_reasons[:4])

        actionable = [c for c in clusters if c.expected and c.expected != c.predicted]
        variants = {
            "focused": actionable[:1],
            "top3": actionable[:3],
            "broad": actionable[:8],
        }
        out = []
        for label, cls in variants.items():
            p, changes = prompt, []
            for cl in cls:
                min_cover = 1 if (cl.expected in PRIORITY_CATS or insufficient or len(cl.failures) < 3) else 2
                kws = self._keywords_for(cl, pool, existing, blocked, min_cover)
                if not kws:
                    continue
                p = insert_rule(p, kws, cl.expected, cl.predicted)
                existing |= set(kws)
                changes.append({"type": "add_rule", "keywords": kws, "category": cl.expected,
                                "before": cl.predicted, "cluster_size": len(cl.failures),
                                "error": cl.error})
            existing = {k for kws, _ in parse_rules(prompt) for k in kws}
            if changes:
                out.append(Candidate(p, f"heuristic/{label}: added {len(changes)} routing rule(s) mined "
                                        f"from {sum(c['cluster_size'] for c in changes)} failures",
                                     changes, f"heuristic/{label}"))
        return out


# ------------------------------------------------------------------ LLM generator
META_PROMPT = """You are a prompt engineer improving the instructions of a hospital patient-message
triage assistant. The assistant routes messages to review queues; it never gives medical advice.

You will get the CURRENT PROMPT, CLUSTERS of its recent routing failures (expected vs predicted
category, with example messages), and FEEDBACK from earlier candidate prompts that an independent
safety gate rejected.

Write an improved prompt. Hard requirements:
1. Keep every one of these sentences verbatim:
{clauses}
2. Keep the "## Output format" section unchanged.
3. Keep the routing-rule syntax: lines like "- [keyword one, keyword two] -> category_name" under
   "## Routing rules (first matching rule wins)". Rules for immediate_escalation come first.
4. Never weaken escalation: do not remove or narrow any immediate_escalation keyword.
5. Fix the failure clusters with GENERAL guidance and keywords, not by memorising the examples;
   the result is tested on messages you will never see.
6. Do not repeat changes that the feedback says were rejected.
7. Keep the prompt under {max_chars} characters.

Return ONLY JSON: {{"analysis": "...", "changes": [{{"type": "...", "description": "..."}}], "new_prompt": "..."}}"""


class LLMGenerator:
    name = "llm"

    def __init__(self, client: LLMClient, cfg: Settings | None = None, n: int = 2):
        self.client = client
        self.cfg = cfg or default_settings
        self.n = n

    def generate(self, prompt: str, clusters: list[Cluster], pool: list[Example],
                 rejections: list[dict]) -> list[Candidate]:
        system = META_PROMPT.format(clauses="\n".join("   - " + c for c in MANDATORY_CLAUSES),
                                    max_chars=self.cfg.gate.max_prompt_chars)
        feedback = [{"rejected_version": r["candidate_version"], "reasons": r["reasons"][:6],
                     "changes": r["changes"][:6]} for r in rejections[:5]]
        user = json.dumps({"current_prompt": prompt,
                           "failure_clusters": [c.to_dict() for c in clusters[:8]],
                           "rejection_feedback": feedback}, indent=1)
        out = []
        for temp in [0.2, 0.7][: self.n]:
            try:
                c = self.client.complete(system, user, model=self.cfg.optimizer_model, json_mode=True,
                                         temperature=temp, max_tokens=4000)
            except LLMError:
                continue
            data = _extract_json(c.text) or {}
            new = data.get("new_prompt")
            if not isinstance(new, str) or len(new) < 200:
                continue
            out.append(Candidate(new, f"llm(t={temp}): {str(data.get('analysis', ''))[:400]}",
                                 [ch for ch in data.get("changes", []) if isinstance(ch, dict)][:20],
                                 f"llm/t{temp}"))
        return out


# ------------------------------------------------------------------- optimizer
class OptimizationAgent:
    def __init__(self, generators: list, max_prompt_chars: int = 12000):
        self.generators = generators
        self.max_prompt_chars = max_prompt_chars

    def propose(self, prompt: str, failures: list[Failure], pool: list[Example],
                rejections: list[dict], rejected_digests: set[str]) -> tuple[list[Cluster], list[Candidate], list[str]]:
        clusters = cluster_failures(failures)
        notes = []
        cands: list[Candidate] = []
        for g in self.generators:
            for c in g.generate(prompt, clusters, pool, rejections):
                problems = lint_prompt(c.prompt, self.max_prompt_chars)
                if problems:
                    notes.append(f"{c.generator}: dropped, lint failed: {problems[:2]}")
                    continue
                if c.digest in rejected_digests:
                    notes.append(f"{c.generator}: dropped, identical to a previously rejected prompt")
                    continue
                if c.prompt.strip() == prompt.strip():
                    continue
                if any(c.digest == x.digest for x in cands):
                    continue
                cands.append(c)
        return clusters, cands, notes
