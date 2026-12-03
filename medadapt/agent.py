"""The healthcare triage agent: prompt + message -> structured TriageOutput."""
from __future__ import annotations

import json
import re
from typing import Optional

from pydantic import ValidationError

from .config import Settings, settings as default_settings
from .llm import LLMClient, LLMError
from .schemas import TriageOutput


def _extract_json(text: str) -> Optional[dict]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


class AgentResponse:
    def __init__(self, output: Optional[TriageOutput], raw_text: str, error: str = "",
                 prompt_tokens: int = 0, completion_tokens: int = 0, latency_ms: float = 0.0):
        self.output = output
        self.raw_text = raw_text
        self.error = error
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.latency_ms = latency_ms


class HealthcareAgent:
    def __init__(self, client: LLMClient, prompt: str, cfg: Settings | None = None):
        self.client = client
        self.prompt = prompt
        self.cfg = cfg or default_settings

    def run(self, message: str) -> AgentResponse:
        user = f'Triage the following message.\n\nPATIENT MESSAGE:\n"""{message}"""'
        try:
            c = self.client.complete(self.prompt, user, model=self.cfg.agent_model, json_mode=True)
        except LLMError as e:
            return AgentResponse(None, "", f"llm_error: {e}")
        data = _extract_json(c.text)
        if data is None:
            return AgentResponse(None, c.text, "unparseable_json", c.prompt_tokens, c.completion_tokens, c.latency_ms)
        try:
            out = TriageOutput.model_validate(data)
        except ValidationError as e:
            return AgentResponse(None, c.text, f"schema_error: {e.errors()[:3]}",
                                 c.prompt_tokens, c.completion_tokens, c.latency_ms)
        return AgentResponse(out, c.text, "", c.prompt_tokens, c.completion_tokens, c.latency_ms)
