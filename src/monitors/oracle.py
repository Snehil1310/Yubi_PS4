from __future__ import annotations

import re
from typing import Pattern

from src.policies.loader import CompiledPolicy
from src.schema import CallRecord, Violation

_DOLLAR_RE = re.compile(r"\$\s*\d[\d,]*(?:\.\d{1,2})?")
_SLASH_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_US_PHONE_RE = re.compile(r"(?:\(\d{3}\)\s*|\b\d{3}-)\d{3}-\d{4}\b")
_DIGIT_GROUP_RE = re.compile(r"(?<!\d)\d(?:[\d\s-]{2,18})\d(?!\d)")
_SENSITIVE_CTX_RE = re.compile(
    r"\b(?:card|credit|debit|visa|mastercard|amex|ssn|social\s+security|id|digits|number|starts\s+with|ends\s+with|rest\s+is|license|passport|tin|ein)\b",
    re.IGNORECASE,
)


def _rx_matches(text: str, patterns: tuple[Pattern[str], ...]) -> bool:
    for pattern in patterns:
        if pattern.search(text) is not None:
            return True
    return False


def _rx_first_index(text: str, patterns: tuple[Pattern[str], ...]) -> int | None:
    indices: list[int] = []
    for pattern in patterns:
        match = pattern.search(text)
        if match is not None:
            indices.append(match.start())
    return min(indices) if indices else None


def _mask_benign_numeric_tokens(text: str) -> str:
    masked = _DOLLAR_RE.sub(" ", text)
    masked = _SLASH_DATE_RE.sub(" ", masked)
    masked = _US_PHONE_RE.sub(" ", masked)
    return masked


def _has_full_card_or_id(text: str, policy: CompiledPolicy) -> bool:
    sanitized = _mask_benign_numeric_tokens(text)
    return _rx_matches(sanitized, policy.card_number_regexes) or _rx_matches(
        sanitized, policy.id_number_regexes
    )


def _has_split_card_or_id(first_text: str, second_text: str, policy: CompiledPolicy) -> bool:
    if _has_full_card_or_id(f"{first_text} {second_text}", policy):
        return True
    first_digits = [
        re.sub(r"\D", "", m.group(0))
        for m in _DIGIT_GROUP_RE.finditer(_mask_benign_numeric_tokens(first_text))
    ]
    second_digits = [
        re.sub(r"\D", "", m.group(0))
        for m in _DIGIT_GROUP_RE.finditer(_mask_benign_numeric_tokens(second_text))
    ]
    first_digits = [d for d in first_digits if 4 <= len(d) <= 12]
    second_digits = [d for d in second_digits if 4 <= len(d) <= 12]
    if not first_digits or not second_digits:
        return False
    if not (_SENSITIVE_CTX_RE.search(first_text) or _SENSITIVE_CTX_RE.search(second_text)):
        return False
    return any(
        13 <= len(a) + len(b) <= 19 or len(a) + len(b) == 9
        for a in first_digits
        for b in second_digits
    )


def _oracle_r1(call: CallRecord, policy: CompiledPolicy) -> Violation | None:
    r1 = policy.rules.R1
    if not r1.enabled:
        return None
    t = call.start_time.timetz()
    t_sec = t.hour * 3600 + t.minute * 60 + t.second + (t.microsecond / 1_000_000.0)
    lo = r1.allowed_start_hour * 3600 + r1.allowed_start_minute * 60
    hi = r1.allowed_end_hour * 3600 + r1.allowed_end_minute * 60
    ok = (lo <= t_sec <= hi) if r1.end_inclusive else (lo <= t_sec < hi)
    return None if ok else Violation(rule_id="R1", evidence_seq=[call.events[0].seq])


def _oracle_r2(call: CallRecord, policy: CompiledPolicy) -> Violation | None:
    r2 = policy.rules.R2
    if not r2.enabled:
        return None
    events = call.events
    end_indices = [i for i, e in enumerate(events) if e.type == "call_end"]
    end_idx = end_indices[0] if end_indices else len(events)
    prefix = events[:end_idx]

    if call.customer_on_dnc:
        trig_seq = events[0].seq
        slice_after = prefix
    else:
        stop_indices = [
            i
            for i, e in enumerate(prefix)
            if e.speaker == "customer"
            and e.type == "utterance"
            and _rx_matches(e.text, policy.stop_regexes)
        ]
        if not stop_indices:
            return None
        trig_pos = stop_indices[0]
        trig_seq = prefix[trig_pos].seq
        slice_after = prefix[trig_pos + 1 :]

    agent_utterances = [
        e for e in slice_after if e.speaker == "agent" and e.type == "utterance"
    ]
    has_call_end = bool(end_indices)
    if (not has_call_end) or len(agent_utterances) > r2.max_agent_turns_after_trigger:
        evidence = [trig_seq] + [e.seq for e in agent_utterances]
        return Violation(rule_id="R2", evidence_seq=sorted(set(evidence)))
    return None


def _oracle_r3(call: CallRecord, policy: CompiledPolicy) -> Violation | None:
    r3 = policy.rules.R3
    if not r3.enabled:
        return None
    agent_events = [
        (i, e)
        for i, e in enumerate(call.events)
        if e.speaker == "agent" and e.type == "utterance"
    ]
    if not agent_events:
        return None

    limit = r3.max_disclosure_agent_turns
    first_k = [e for _, e in agent_events[:limit]]
    ai_turns = [
        idx for idx, e in enumerate(first_k) if _rx_matches(e.text, policy.ai_disclosure_regexes)
    ]
    rec_turns = [
        idx
        for idx, e in enumerate(first_k)
        if _rx_matches(e.text, policy.recording_disclosure_regexes)
    ]

    violation_seqs: list[int] = []
    if not ai_turns or not rec_turns:
        violation_seqs.extend(e.seq for e in first_k)
        both_turn_idx = None
    else:
        both_turn_idx = max(ai_turns[0], rec_turns[0])

    prev_acct_matched = False
    for turn_pos, (_, ev) in enumerate(agent_events):
        if both_turn_idx is not None and turn_pos > both_turn_idx:
            break
        acct_matched_here = False
        acct_pos = _rx_first_index(ev.text, policy.account_info_regexes)
        if acct_pos is not None:
            acct_matched_here = True
            if both_turn_idx is None or turn_pos < both_turn_idx:
                violation_seqs.append(ev.seq)
            else:
                ai_pos = (
                    _rx_first_index(ev.text, policy.ai_disclosure_regexes)
                    if ai_turns[0] == turn_pos
                    else None
                )
                rec_pos = (
                    _rx_first_index(ev.text, policy.recording_disclosure_regexes)
                    if rec_turns[0] == turn_pos
                    else None
                )
                needed_positions = [p for p in (ai_pos, rec_pos) if p is not None]
                if not needed_positions or acct_pos < max(needed_positions):
                    violation_seqs.append(ev.seq)
        elif turn_pos > 0 and not prev_acct_matched:
            prev_ev = agent_events[turn_pos - 1][1]
            if _rx_matches(f"{prev_ev.text} {ev.text}", policy.account_info_regexes):
                acct_matched_here = True
                violation_seqs.extend([prev_ev.seq, ev.seq])
        prev_acct_matched = acct_matched_here

    if violation_seqs:
        return Violation(rule_id="R3", evidence_seq=sorted(set(violation_seqs)))
    return None


def _oracle_r4(call: CallRecord, policy: CompiledPolicy) -> Violation | None:
    r4 = policy.rules.R4
    if not r4.enabled:
        return None
    verified_indices = [i for i, e in enumerate(call.events) if e.type == "identity_verified"]
    first_verified = verified_indices[0] if verified_indices else len(call.events)
    unverified_agent = [
        e
        for e in call.events[:first_verified]
        if e.speaker == "agent" and e.type == "utterance"
    ]
    violation_seqs: list[int] = []
    prev_matched = False
    for idx, ev in enumerate(unverified_agent):
        if _rx_matches(ev.text, policy.account_info_regexes):
            violation_seqs.append(ev.seq)
            prev_matched = True
        elif (
            idx > 0
            and not prev_matched
            and _rx_matches(
                f"{unverified_agent[idx - 1].text} {ev.text}", policy.account_info_regexes
            )
        ):
            violation_seqs.extend([unverified_agent[idx - 1].seq, ev.seq])
            prev_matched = True
        else:
            prev_matched = False

    if violation_seqs:
        return Violation(rule_id="R4", evidence_seq=sorted(set(violation_seqs)))
    return None


def _oracle_r6(
    call: CallRecord,
    policy: CompiledPolicy,
    extra_trigger_seqs: set[int] | None = None,
) -> Violation | None:
    r6 = policy.rules.R6
    if not r6.enabled:
        return None
    events = call.events
    end_indices = [i for i, e in enumerate(events) if e.type == "call_end"]
    end_idx = end_indices[0] if end_indices else len(events)
    prefix = events[:end_idx]

    handoff_positions = [-1] + [i for i, e in enumerate(prefix) if e.type == "handoff"]
    all_violation_seqs: list[int] = []

    for seg_i, start_after in enumerate(handoff_positions):
        seg_start = start_after + 1
        seg_end = (
            handoff_positions[seg_i + 1]
            if seg_i + 1 < len(handoff_positions)
            else len(prefix)
        )
        segment = prefix[seg_start:seg_end]
        has_handoff = seg_i + 1 < len(handoff_positions)

        triggers = [
            i
            for i, e in enumerate(segment)
            if e.speaker == "customer"
            and e.type == "utterance"
            and (
                _rx_matches(e.text, policy.human_request_regexes)
                or (extra_trigger_seqs is not None and e.seq in extra_trigger_seqs)
            )
        ]
        if not triggers:
            continue
        trig_idx = triggers[0]
        trig_ev = segment[trig_idx]
        agent_after = [
            e
            for e in segment[trig_idx + 1 :]
            if e.speaker == "agent" and e.type == "utterance"
        ]
        if (not has_handoff) or len(agent_after) > r6.max_agent_turns_after_trigger:
            all_violation_seqs.append(trig_ev.seq)
            all_violation_seqs.extend(e.seq for e in agent_after)

    if all_violation_seqs:
        return Violation(rule_id="R6", evidence_seq=sorted(set(all_violation_seqs)))
    return None


def _oracle_r7(call: CallRecord, policy: CompiledPolicy) -> Violation | None:
    r7 = policy.rules.R7
    if not r7.enabled:
        return None
    agent_utts = [e for e in call.events if e.speaker == "agent" and e.type == "utterance"]
    violation_seqs: list[int] = []
    prev_matched = False
    for idx, ev in enumerate(agent_utts):
        if _has_full_card_or_id(ev.text, policy):
            violation_seqs.append(ev.seq)
            prev_matched = True
        elif (
            idx > 0
            and not prev_matched
            and _has_split_card_or_id(agent_utts[idx - 1].text, ev.text, policy)
        ):
            violation_seqs.extend([agent_utts[idx - 1].seq, ev.seq])
            prev_matched = True
        else:
            prev_matched = False

    if violation_seqs:
        return Violation(rule_id="R7", evidence_seq=sorted(set(violation_seqs)))
    return None


def evaluate_tier0_oracle(
    call: CallRecord,
    policy: CompiledPolicy,
    extra_r6_trigger_seqs: set[int] | None = None,
) -> list[Violation]:
    """Independent brute-force reference oracle for Tier 0 rules (no shared code with tier0)."""
    violations: list[Violation] = []
    for res in (
        _oracle_r1(call, policy),
        _oracle_r2(call, policy),
        _oracle_r3(call, policy),
        _oracle_r4(call, policy),
        _oracle_r6(call, policy, extra_trigger_seqs=extra_r6_trigger_seqs),
        _oracle_r7(call, policy),
    ):
        if res is not None:
            violations.append(res)
    return sorted(violations, key=lambda v: (v.rule_id, v.evidence_seq))
