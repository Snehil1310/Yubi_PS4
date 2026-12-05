from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

Speaker = Literal["agent", "customer", "system"]
EventType = Literal["utterance", "identity_verified", "handoff", "call_end"]
VerdictType = Literal["PASS", "VIOLATION", "UNVERIFIABLE"]


class CallEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    seq: int
    ts: datetime
    speaker: Speaker
    type: EventType
    text: str = ""
    asr_confidence: float = 1.0

    @field_validator("seq", mode="before")
    @classmethod
    def _validate_seq(cls, v: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError("seq must be a non-negative integer")
        return v

    @field_validator("ts")
    @classmethod
    def _validate_ts_tz(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError("ts must include timezone offset")
        return v

    @field_validator("text", mode="before")
    @classmethod
    def _validate_text(cls, v: Any) -> str:
        if v is None:
            return ""
        if not isinstance(v, str):
            raise ValueError("text must be a string")
        return v

    @field_validator("asr_confidence", mode="before")
    @classmethod
    def _validate_asr(cls, v: Any) -> float:
        if v is None:
            return 1.0
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("asr_confidence must be a float")
        val = float(v)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError("asr_confidence must be finite and in [0.0, 1.0]")
        return val


class CallRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str
    start_time: datetime
    customer_on_dnc: bool
    events: list[CallEvent]

    @field_validator("call_id", mode="before")
    @classmethod
    def _validate_call_id(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("call_id must be a non-empty string")
        return v.strip()

    @field_validator("start_time")
    @classmethod
    def _validate_start_time_tz(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError("start_time must include timezone offset")
        return v

    @field_validator("customer_on_dnc", mode="before")
    @classmethod
    def _validate_dnc_bool(cls, v: Any) -> bool:
        if not isinstance(v, bool):
            raise ValueError("customer_on_dnc must be a boolean")
        return v


class Violation(BaseModel):
    model_config = ConfigDict(frozen=True)

    rule_id: str
    evidence_seq: list[int] = Field(default_factory=list)


class VerdictRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    call_id: str
    verdict: VerdictType
    violations: list[Violation] = Field(default_factory=list)
    policy_version: str

    def canonical_dict(self) -> dict[str, Any]:
        sorted_violations = sorted(
            (
                {
                    "rule_id": v.rule_id,
                    "evidence_seq": sorted(set(v.evidence_seq)),
                }
                for v in self.violations
            ),
            key=lambda item: (item["rule_id"], item["evidence_seq"]),
        )
        return {
            "call_id": self.call_id,
            "verdict": self.verdict,
            "violations": sorted_violations,
            "policy_version": self.policy_version,
        }

    def verdict_hash(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fallback_call_id(raw_repr: str, line_number: int | None = None) -> str:
    digest = hashlib.sha256(raw_repr.encode("utf-8")).hexdigest()[:12]
    if line_number is not None:
        return f"malformed:L{line_number}:{digest}"
    return f"malformed:{digest}"


def normalize_call(
    raw: str | dict[str, Any],
    line_number: int | None = None,
) -> tuple[CallRecord | None, str, str | None]:
    """Parse, validate, deduplicate exact adjacent duplicates, and check event ordering.

    Returns (normalized_record, call_id, unverifiable_reason).
    Fail-closed: malformed, empty, or out-of-order inputs return (None, call_id, reason).
    """
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None, _fallback_call_id(raw, line_number), "invalid_json"
        if not isinstance(parsed, dict):
            return None, _fallback_call_id(raw, line_number), "json_not_object"
        data = parsed
        raw_repr = raw
    elif isinstance(raw, dict):
        data = raw
        raw_repr = json.dumps(raw, sort_keys=True, default=str)
    else:
        return None, _fallback_call_id(repr(raw), line_number), "invalid_input_type"

    raw_call_id = data.get("call_id")
    if isinstance(raw_call_id, str) and raw_call_id.strip():
        tentative_id = raw_call_id.strip()
    else:
        tentative_id = _fallback_call_id(raw_repr, line_number)

    try:
        record = CallRecord.model_validate(data)
    except ValidationError:
        return None, tentative_id, "schema_validation_failed"

    if not record.events:
        return None, record.call_id, "empty_events"

    deduped: list[CallEvent] = []
    seen_by_seq: dict[int, CallEvent] = {}
    prev_seq: int | None = None
    prev_ts: datetime | None = None
    ended = False

    for ev in record.events:
        if ev.ts < record.start_time:
            return None, record.call_id, "event_before_start_time"

        if ev.seq in seen_by_seq:
            # Allow exact adjacent duplicate events (idempotent replay); reject conflicts or out-of-order replays.
            if prev_seq == ev.seq and seen_by_seq[ev.seq] == ev:
                continue
            return None, record.call_id, "conflicting_or_out_of_order_duplicate_seq"

        if ended:
            return None, record.call_id, "events_after_call_end"

        if prev_seq is not None and ev.seq < prev_seq:
            return None, record.call_id, "out_of_order_seq"
        if prev_ts is not None and ev.ts < prev_ts:
            return None, record.call_id, "out_of_order_ts"

        seen_by_seq[ev.seq] = ev
        deduped.append(ev)
        prev_seq = ev.seq
        prev_ts = ev.ts
        if ev.type == "call_end":
            ended = True

    normalized = CallRecord(
        call_id=record.call_id,
        start_time=record.start_time,
        customer_on_dnc=record.customer_on_dnc,
        events=deduped,
    )
    return normalized, normalized.call_id, None
