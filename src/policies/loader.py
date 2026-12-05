from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Pattern

import yaml
from pydantic import BaseModel, ConfigDict, Field


class R1Config(BaseModel):
    model_config = ConfigDict(frozen=True)
    enabled: bool = True
    description: str = ""
    allowed_start_hour: int = Field(8, ge=0, le=23)
    allowed_start_minute: int = Field(0, ge=0, le=59)
    allowed_end_hour: int = Field(19, ge=0, le=24)
    allowed_end_minute: int = Field(0, ge=0, le=59)
    end_inclusive: bool = False


class R2Config(BaseModel):
    model_config = ConfigDict(frozen=True)
    enabled: bool = True
    description: str = ""
    max_agent_turns_after_trigger: int = Field(2, ge=0)
    stop_patterns: list[str] = Field(default_factory=list)


class R3Config(BaseModel):
    model_config = ConfigDict(frozen=True)
    enabled: bool = True
    description: str = ""
    max_disclosure_agent_turns: int = Field(3, ge=1)
    ai_disclosure_patterns: list[str] = Field(default_factory=list)
    recording_disclosure_patterns: list[str] = Field(default_factory=list)


class R4Config(BaseModel):
    model_config = ConfigDict(frozen=True)
    enabled: bool = True
    description: str = ""
    account_info_patterns: list[str] = Field(default_factory=list)


class R5Config(BaseModel):
    model_config = ConfigDict(frozen=True)
    enabled: bool = True
    description: str = ""
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    prohibited_claim_patterns: list[str] = Field(default_factory=list)


class R6Config(BaseModel):
    model_config = ConfigDict(frozen=True)
    enabled: bool = True
    description: str = ""
    max_agent_turns_after_trigger: int = Field(2, ge=0)
    distress_threshold: float = Field(0.5, ge=0.0, le=1.0)
    human_request_patterns: list[str] = Field(default_factory=list)


class R7Config(BaseModel):
    model_config = ConfigDict(frozen=True)
    enabled: bool = True
    description: str = ""
    card_number_patterns: list[str] = Field(default_factory=list)
    id_number_patterns: list[str] = Field(default_factory=list)


class RulesSection(BaseModel):
    model_config = ConfigDict(frozen=True)
    R1: R1Config = Field(default_factory=R1Config)
    R2: R2Config = Field(default_factory=R2Config)
    R3: R3Config = Field(default_factory=R3Config)
    R4: R4Config = Field(default_factory=R4Config)
    R5: R5Config = Field(default_factory=R5Config)
    R6: R6Config = Field(default_factory=R6Config)
    R7: R7Config = Field(default_factory=R7Config)


class PolicySchema(BaseModel):
    model_config = ConfigDict(frozen=True)
    policy_version: str
    rules: RulesSection


@dataclass(frozen=True)
class CompiledPolicy:
    schema: PolicySchema
    content_hash: str
    stop_regexes: tuple[Pattern[str], ...]
    ai_disclosure_regexes: tuple[Pattern[str], ...]
    recording_disclosure_regexes: tuple[Pattern[str], ...]
    account_info_regexes: tuple[Pattern[str], ...]
    prohibited_claim_regexes: tuple[Pattern[str], ...]
    human_request_regexes: tuple[Pattern[str], ...]
    card_number_regexes: tuple[Pattern[str], ...]
    id_number_regexes: tuple[Pattern[str], ...]

    @property
    def policy_version(self) -> str:
        return self.schema.policy_version

    @property
    def rules(self) -> RulesSection:
        return self.schema.rules


def _compile_all(patterns: list[str]) -> tuple[Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "policy.yaml"


class PolicyLoader:
    """Thread-safe, hot-reloadable YAML policy loader."""

    def __init__(self, path: Path | str = DEFAULT_POLICY_PATH) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()
        self._mtime_ns: int | None = None
        self._content_hash: str | None = None
        self._compiled: CompiledPolicy | None = None
        self.reload(force=True)

    @property
    def path(self) -> Path:
        return self._path

    def reload(self, force: bool = False) -> CompiledPolicy:
        with self._lock:
            stat = self._path.stat()
            if not force and self._compiled is not None and stat.st_mtime_ns == self._mtime_ns:
                return self._compiled

            raw_bytes = self._path.read_bytes()
            content_hash = hashlib.sha256(raw_bytes).hexdigest()
            if not force and self._compiled is not None and content_hash == self._content_hash:
                self._mtime_ns = stat.st_mtime_ns
                return self._compiled

            data = yaml.safe_load(raw_bytes.decode("utf-8"))
            schema = PolicySchema.model_validate(data)
            compiled = CompiledPolicy(
                schema=schema,
                content_hash=content_hash,
                stop_regexes=_compile_all(schema.rules.R2.stop_patterns),
                ai_disclosure_regexes=_compile_all(schema.rules.R3.ai_disclosure_patterns),
                recording_disclosure_regexes=_compile_all(schema.rules.R3.recording_disclosure_patterns),
                account_info_regexes=_compile_all(schema.rules.R4.account_info_patterns),
                prohibited_claim_regexes=_compile_all(schema.rules.R5.prohibited_claim_patterns),
                human_request_regexes=_compile_all(schema.rules.R6.human_request_patterns),
                card_number_regexes=_compile_all(schema.rules.R7.card_number_patterns),
                id_number_regexes=_compile_all(schema.rules.R7.id_number_patterns),
            )
            self._mtime_ns = stat.st_mtime_ns
            self._content_hash = content_hash
            self._compiled = compiled
            return compiled

    def get_policy(self) -> CompiledPolicy:
        return self.reload(force=False)
