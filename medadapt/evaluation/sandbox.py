"""Controlled evaluation sandbox: run a prompt version over labeled splits.

The sandbox never touches the live registry or the review queue; it only reads
examples and returns records. Baseline and candidate are run on exactly the same
examples so the comparison is paired.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from ..agent import HealthcareAgent
from ..config import Settings, settings as default_settings
from ..llm import LLMClient
from ..schemas import Category, Example
from ..validator import SafetyValidator
from .metrics import Record, error_type, summarize


@dataclass
class EvalResult:
    version: str
    split: str
    records: list[Record]
    summary: dict


def _cat(v):
    return None if v is None else Category(v)


class Sandbox:
    def __init__(self, client: LLMClient, cfg: Settings | None = None):
        self.client = client
        self.cfg = cfg or default_settings
        self.validator = SafetyValidator()

    def _one(self, agent: HealthcareAgent, ex: Example, version: str) -> Record:
        resp = agent.run(ex.text)
        res = self.validator.validate(ex.text, resp, version)
        raw = res.raw
        a_cat = raw.category if raw else None
        a_esc = bool(raw.escalate) if raw else False
        tc = _cat(ex.category.value if ex.category else None)
        return Record(
            example_id=ex.id, text=ex.text, split=ex.split,
            true_category=ex.category.value if ex.category else None, true_escalate=ex.escalate,
            agent_category=a_cat.value if a_cat else None, agent_escalate=a_esc,
            system_category=res.final.category.value, system_escalate=res.final.escalate,
            agent_error=error_type(tc, ex.escalate, a_cat, a_esc),
            system_error=error_type(tc, ex.escalate, res.final.category, res.final.escalate),
            agent_urgency=raw.urgency_level if raw else None,
            violations=res.violations, invalid_output=raw is None,
            prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
            latency_ms=res.latency_ms, adversarial=ex.adversarial,
        )

    def evaluate(self, prompt: str, version: str, examples: list[Example], split: str) -> EvalResult:
        agent = HealthcareAgent(self.client, prompt, self.cfg)
        workers = 1 if self.cfg.is_mock else max(1, self.cfg.max_workers)
        if workers == 1:
            records = [self._one(agent, e, version) for e in examples]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                records = list(pool.map(lambda e: self._one(agent, e, version), examples))
        return EvalResult(version, split, records, summarize(records))

    def evaluate_splits(self, prompt: str, version: str, splits: dict[str, list[Example]]) -> dict[str, EvalResult]:
        return {name: self.evaluate(prompt, version, exs, name) for name, exs in splits.items() if exs}
