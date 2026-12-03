"""Prompt registry: versioning, human-authorized deployment, rollback.

A prompt can only become active if
  (a) the acceptance gate marked it ``eligible``, and
  (b) a named human authorized the deployment.
Nothing is deployed automatically.
"""
from __future__ import annotations

from .prompts import SEED_PROMPT, lint_prompt
from .store import Repository


class RegistryError(RuntimeError):
    pass


class PromptRegistry:
    def __init__(self, repo: Repository):
        self.repo = repo
        if self.repo.active_prompt() is None:
            problems = lint_prompt(SEED_PROMPT)
            if problems:
                raise RegistryError(f"seed prompt fails lint: {problems}")
            self.repo.add_prompt("v1", SEED_PROMPT, "active", rationale="Hand-written seed prompt.")
            self.repo.log_deployment("v1", "seed", "system", "initial deployment")

    def active(self) -> dict:
        p = self.repo.active_prompt()
        assert p is not None
        return p

    def register_candidate(self, text: str, parent: str, rationale: str, changes: list) -> str:
        version = self.repo.next_version()
        self.repo.add_prompt(version, text, "candidate", parent=parent, rationale=rationale, changes=changes)
        return version

    def mark(self, version: str, status: str) -> None:
        if status not in ("eligible", "rejected", "candidate"):
            raise RegistryError(f"bad status {status}")
        self.repo.set_prompt_status(version, status)

    def deploy(self, version: str, actor: str, note: str = "") -> None:
        if not actor or not actor.strip():
            raise RegistryError("deployment requires a named human approver")
        p = self.repo.get_prompt(version)
        if p is None:
            raise RegistryError(f"unknown version {version}")
        if p["status"] != "eligible":
            raise RegistryError(f"{version} is '{p['status']}'; only gate-eligible prompts can be deployed")
        if lint_prompt(p["text"]):
            raise RegistryError(f"{version} fails operational lint; refusing to deploy")
        current = self.active()
        self.repo.set_prompt_status(current["version"], "retired")
        self.repo.set_prompt_status(version, "active")
        self.repo.authorize(version, actor)
        self.repo.log_deployment(version, "deploy", actor, note)

    def rollback(self, actor: str, note: str = "") -> str:
        """Re-activate the version that was active before the current one."""
        if not actor or not actor.strip():
            raise RegistryError("rollback requires a named human")
        history = [d for d in self.repo.deployments() if d["action"] in ("seed", "deploy", "rollback")]
        current = self.active()["version"]
        # walk back through activations to find the previous distinct version
        activations = [d["version"] for d in history]
        prev = None
        for v in reversed(activations[:-1]):
            if v != current:
                prev = v
                break
        if prev is None:
            raise RegistryError("no earlier version to roll back to")
        self.repo.set_prompt_status(current, "retired")
        self.repo.set_prompt_status(prev, "active")
        self.repo.log_deployment(prev, "rollback", actor, note or f"rollback from {current}")
        return prev
