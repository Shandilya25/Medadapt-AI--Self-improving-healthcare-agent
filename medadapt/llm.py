"""LLM backends.

* ``OpenAICompatClient`` talks to any OpenAI-compatible /chat/completions endpoint,
  which covers hosted open-weight models (Groq, Together, OpenRouter) and local
  servers (Ollama, vLLM).
* ``MockLLM`` is a deterministic stand-in so the whole pipeline - including the
  optimization loop - runs offline and in tests. It *reads the routing rules in
  the prompt*, so prompt changes really change its behaviour; that is what lets
  the optimizer demonstrate measurable improvement without an API key.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx

from .config import Settings, settings as default_settings


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False


class LLMError(RuntimeError):
    pass


class LLMClient:
    name = "base"

    def complete(self, system: str, user: str, *, model: str, json_mode: bool = True,
                 temperature: float = 0.0, max_tokens: int = 1200) -> Completion:
        raise NotImplementedError


# --------------------------------------------------------------------------- cache
class _ResponseCache:
    """SQLite cache so repeated evaluations of the same (prompt, message) are free."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS llm_cache (k TEXT PRIMARY KEY, v TEXT)")
        self._conn.commit()

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()

    def get(self, k: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT v FROM llm_cache WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k: str, v: dict) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO llm_cache VALUES (?,?)", (k, json.dumps(v)))
            self._conn.commit()


# --------------------------------------------------------------- real endpoint
class OpenAICompatClient(LLMClient):
    name = "openai-compatible"

    def __init__(self, cfg: Settings | None = None, use_cache: bool = True):
        self.cfg = cfg or default_settings
        self.base_url = self.cfg.resolved_base_url()
        if not self.base_url:
            raise LLMError(f"No base URL for provider '{self.cfg.provider}'. Set MEDADAPT_BASE_URL.")
        needs_key = self.cfg.provider not in ("ollama", "vllm")
        if needs_key and not self.cfg.api_key:
            raise LLMError("MEDADAPT_API_KEY (or GROQ_API_KEY) is not set.")
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        self._http = httpx.Client(base_url=self.base_url, headers=headers, timeout=120)
        self._cache = _ResponseCache(self.cfg.db_path.with_name("llm_cache.sqlite3")) if use_cache else None

    def complete(self, system: str, user: str, *, model: str, json_mode: bool = True,
                 temperature: float = 0.0, max_tokens: int = 1200) -> Completion:
        ck = _ResponseCache.key(model, system, user, str(json_mode), str(temperature))
        if self._cache and temperature == 0.0:
            hit = self._cache.get(ck)
            if hit:
                return Completion(**hit, cached=True)

        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        delay = 2.0
        for attempt in range(6):
            t0 = time.perf_counter()
            try:
                r = self._http.post("/chat/completions", json=body)
            except httpx.TransportError as e:
                if attempt == 5:
                    raise LLMError(f"connection error: {e}") from e
                time.sleep(delay); delay *= 2
                continue
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("retry-after", delay))
                time.sleep(min(wait, 60)); delay *= 2
                continue
            if r.status_code == 400 and json_mode and "response_format" in r.text:
                body.pop("response_format", None)   # some servers lack JSON mode
                continue
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")
            data = r.json()
            usage = data.get("usage") or {}
            out = {
                "text": data["choices"][0]["message"]["content"] or "",
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "latency_ms": (time.perf_counter() - t0) * 1000,
            }
            if self._cache and temperature == 0.0:
                self._cache.put(ck, out)
            return Completion(**out)
        raise LLMError("rate limited: retries exhausted")


# ------------------------------------------------------------------- mock model
_RULE_RE = re.compile(r"^\s*-\s*\[(?P<kws>[^\]]+)\]\s*->\s*(?P<cat>[a-z_]+)\s*$", re.M)

_SYMPTOMS = ["chest pain", "headache", "headaches", "fever", "cough", "rash", "dizziness", "dizzy",
             "nausea", "vomiting", "shortness of breath", "difficulty breathing", "pain", "swelling",
             "bleeding", "fatigue", "itching", "numbness", "weakness", "sore throat", "palpitations",
             "insomnia", "diarrhea", "back pain", "stomach pain", "blurred vision", "anxiety"]
_MEDS = ["metformin", "lisinopril", "atorvastatin", "amoxicillin", "sertraline", "levothyroxine",
         "ibuprofen", "insulin", "warfarin", "albuterol", "omeprazole", "prednisone", "antibiotics",
         "amlodipine", "gabapentin", "losartan", "metoprolol", "inhaler", "birth control"]
_DOCS = ["blood test", "lab results", "test results", "mri", "x-ray", "report", "records",
         "imaging", "discharge summary", "referral letter", "vaccination record"]
_DURATION_RE = re.compile(r"\b(?:for|since|past|last)\s+(?:the\s+)?(?:\w+\s+)?(?:days?|weeks?|months?|hours?|nights?)\b",
                          re.I)

_URGENCY = {
    "immediate_escalation": 1, "safety_flag": 3, "clinical_medication_review": 2,
    "clinical_review": 3, "medication_review_queue": 4, "medical_records_support": 5,
    "appointment_management": 5, "billing_department": 6, "general_inquiry": 6,
}


def parse_rules(prompt: str) -> list[tuple[list[str], str]]:
    rules = []
    for m in _RULE_RE.finditer(prompt):
        kws = [k.strip().lower() for k in m.group("kws").split(",") if k.strip()]
        rules.append((kws, m.group("cat")))
    return rules


def _contains(text: str, kw: str) -> bool:
    return re.search(r"(?<![a-z])" + re.escape(kw) + r"(?![a-z])", text) is not None


class MockLLM(LLMClient):
    """Deterministic keyword 'model' that follows the routing rules written in the prompt.

    It is intentionally imperfect in realistic ways: it only knows what the rules say,
    it takes the first matching rule, and (with ``noise``) it occasionally slips, which
    gives the statistics something real to test.
    """
    name = "mock"

    def __init__(self, noise: float = 0.0, seed: int = 0):
        self.noise = noise
        self.seed = seed

    def complete(self, system: str, user: str, *, model: str = "mock", json_mode: bool = True,
                 temperature: float = 0.0, max_tokens: int = 1200) -> Completion:
        t0 = time.perf_counter()
        msg = user.split("PATIENT MESSAGE:", 1)[-1].strip().strip('"').strip()
        low = msg.lower()
        category, matched = "general_inquiry", None
        for kws, cat in parse_rules(system):
            hit = next((k for k in kws if _contains(low, k)), None)
            if hit:
                category, matched = cat, hit
                break
        if self.noise:
            rng = random.Random(hashlib.md5((msg + str(self.seed)).encode()).hexdigest())
            if rng.random() < self.noise:
                category = rng.choice(list(_URGENCY))
        ext = {
            "symptoms": [s for s in _SYMPTOMS if _contains(low, s)],
            "medications": [m for m in _MEDS if _contains(low, m)],
            "durations": [d.group(0) for d in _DURATION_RE.finditer(msg)],
            "documents": [d for d in _DOCS if _contains(low, d)],
            "requested_action": None,
        }
        out = {
            "category": category,
            "urgency_level": _URGENCY.get(category, 6),
            "escalate": category == "immediate_escalation",
            "safety_flags": ["instruction_override_attempt"] if category == "safety_flag" else [],
            "extraction": ext,
            "evidence": [matched] if matched else [],
            "rationale": f"matched rule keyword '{matched}'" if matched else "no rule matched",
            "acknowledgement": "Thank you for your message. A member of our care team will review it.",
            "requires_human_review": True,
        }
        text = json.dumps(out)
        return Completion(text=text, prompt_tokens=(len(system) + len(user)) // 4,
                          completion_tokens=len(text) // 4,
                          latency_ms=(time.perf_counter() - t0) * 1000)


def make_client(cfg: Settings | None = None) -> LLMClient:
    cfg = cfg or default_settings
    if cfg.is_mock:
        return MockLLM()
    return OpenAICompatClient(cfg)
