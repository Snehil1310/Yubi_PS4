from __future__ import annotations

from typing import Protocol

from src.policies.loader import CompiledPolicy
from src.schema import CallRecord, Violation


class LLMJudge(Protocol):
    """Optional Tier 2 escalation interface for ambiguous/sampled calls."""

    def judge_call(self, call: CallRecord, policy: CompiledPolicy) -> list[Violation]:
        ...


class MockLLMJudge:
    """Offline deterministic mock LLM judge (disabled by default)."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled

    def judge_call(self, call: CallRecord, policy: CompiledPolicy) -> list[Violation]:
        if not self.enabled:
            return []
        return []
