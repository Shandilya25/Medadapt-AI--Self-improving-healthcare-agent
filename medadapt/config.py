"""Runtime settings, read from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")

# Known OpenAI-compatible endpoints for open-weight models.
PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "together": "https://api.together.xyz/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
    "vllm": "http://localhost:8000/v1",
}


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class GateThresholds:
    alpha: float = 0.05                     # significance level for McNemar / bootstrap
    bootstrap_iters: int = 2000
    min_cost_reduction: float = 0.0         # require CI upper bound of (cand - base) cost < -this
    max_escalation_precision_drop: float = 0.05
    max_category_drop: float = 0.05        # absolute accuracy drop allowed per category
    min_category_n: int = 8                 # categories smaller than this are not regression-tested
    max_new_errors_frac: float = 0.03       # newly-wrong cases / n
    max_overfit_gap: float = 0.15           # train gain minus dev gain (memorising mined failures)
    min_transfer_ratio: float = 0.2         # held-out (shifted phrasing) gain must be >= this x dev gain
    max_prompt_chars: int = 12000
    max_cost_increase_frac: float = 0.30    # estimated tokens per message


@dataclass
class Settings:
    provider: str = _env("MEDADAPT_PROVIDER", "mock")           # mock | groq | together | openrouter | ollama | vllm | custom
    base_url: str = _env("MEDADAPT_BASE_URL", "")
    api_key: str = _env("MEDADAPT_API_KEY", os.environ.get("GROQ_API_KEY", ""))
    agent_model: str = _env("MEDADAPT_AGENT_MODEL", "llama-3.3-70b-versatile")
    optimizer_model: str = _env("MEDADAPT_OPTIMIZER_MODEL", "llama-3.3-70b-versatile")
    max_workers: int = int(_env("MEDADAPT_MAX_WORKERS", "4"))
    db_path: Path = Path(_env("MEDADAPT_DB", str(ROOT / "data" / "medadapt.sqlite3")))
    seed: int = int(_env("MEDADAPT_SEED", "7"))
    gate: GateThresholds = field(default_factory=GateThresholds)

    def resolved_base_url(self) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")
        return PROVIDER_BASE_URLS.get(self.provider, "")

    @property
    def is_mock(self) -> bool:
        return self.provider == "mock"


settings = Settings()
