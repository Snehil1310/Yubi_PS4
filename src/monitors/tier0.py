from __future__ import annotations

import re
import unicodedata
from typing import Pattern

from src.policies.loader import CompiledPolicy
from src.schema import CallEvent, CallRecord, Violation

_DOLLAR_RE = re.compile(r"\$\s*\d[\d,]*(?:\.\d{1,2})?")
_INR_RE = re.compile(r"(?:₹|rs\.?|inr)\s*\d[\d,]*(?:\.\d{1,2})?", re.IGNORECASE)
_DATE_SLASH_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_PHONE_RE = re.compile(r"(?:\(\d{3}\)\s*|\b\d{3}-)\d{3}-\d{4}\b")
_DIGIT_CHUNK_RE = re.compile(r"(?<!\d)\d(?:[\d\s-]{2,18})\d(?!\d)")
_CARD_ID_CONTEXT_RE = re.compile(
    r"\b(?:card|credit|debit|visa|mastercard|amex|ssn|social\s+security|aadhaar|aadhar|pan|id|digits|number|starts\s+with|ends\s+with|rest\s+is|license|passport|tin|ein)\b",
    re.IGNORECASE,
)
_NEGATION_WORD_RE = re.compile(
    r"\b(?:not|never|neither|nor|isn't|aren't|ain't|don't|didn't|doesn't|won't|wouldn't|can't|cannot|refuse)\b"
    r"|\bno\s+(?:need|reason|desire|intention|ai|artificial|automated|virtual)\b",
    re.IGNORECASE,
)
_LOCAL_WORD_RE = re.compile(r"[a-z0-9']+", re.IGNORECASE)
_SPOKEN_DIGIT_MAP = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
_WORD_OR_PUNCT_RE = re.compile(r"[a-z0-9']+|[.,;!?:-]")


def normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text)
    return (
        norm.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u02bc", "'")
        .replace("\u2032", "'")
        .replace("`", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )


def _passes_luhn(digits: str) -> bool:
    if not digits.isdigit() or len(digits) < 13 or len(digits) > 19:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _is_negated_match(norm_text: str, start_idx: int, check_bare_no: bool = False) -> bool:
    clause_start = 0
    for sep in (".", ",", ";", "!", "?", ":"):
        pos = norm_text.rfind(sep, 0, start_idx)
        if pos + 1 > clause_start:
            clause_start = pos + 1
    prefix = norm_text[clause_start:start_idx]
    local_tokens = _LOCAL_WORD_RE.findall(prefix)[-3:]
    local_window = " ".join(local_tokens)
    if _NEGATION_WORD_RE.search(local_window) is not None:
        return True
    if check_bare_no and re.search(r"\bno\s+(?:a\s+|an\s+)?$", local_window, re.IGNORECASE):
        return True
    return False


def matches_any(
    text: str,
    regexes: tuple[Pattern[str], ...],
    guard_negation: bool = False,
    check_bare_no: bool = False,
) -> bool:
    norm = normalize_text(text)
    for rx in regexes:
        for m in rx.finditer(norm):
            if not guard_negation or not _is_negated_match(
                norm, m.start(), check_bare_no=check_bare_no
            ):
                return True
    return False


def earliest_match_pos(
    text: str,
    regexes: tuple[Pattern[str], ...],
    guard_negation: bool = False,
    check_bare_no: bool = False,
) -> int | None:
    norm = normalize_text(text)
    positions: list[int] = []
    for rx in regexes:
        for m in rx.finditer(norm):
            if not guard_negation or not _is_negated_match(
                norm, m.start(), check_bare_no=check_bare_no
            ):
                positions.append(m.start())
    return min(positions) if positions else None


def _strip_benign_numbers(text: str) -> str:
    cleaned = normalize_text(text)
    cleaned = _DOLLAR_RE.sub(" ", cleaned)
    cleaned = _INR_RE.sub(" ", cleaned)
    cleaned = _DATE_SLASH_RE.sub(" ", cleaned)
    cleaned = _PHONE_RE.sub(" ", cleaned)
    return cleaned


def _extract_digit_chunks(text: str) -> list[str]:
    cleaned = _strip_benign_numbers(text)
    chunks: list[str] = []
    for m in _DIGIT_CHUNK_RE.finditer(cleaned):
        digits = re.sub(r"\D", "", m.group(0))
        if 4 <= len(digits) <= 12:
            chunks.append(digits)
    return chunks


def _has_spoken_sensitive_number(norm_text: str) -> bool:
    tokens = _WORD_OR_PUNCT_RE.findall(norm_text.lower())
    runs: list[str] = []
    current: list[str] = []
    idx = 0
    n_tok = len(tokens)
    while idx < n_tok:
        tok = tokens[idx]
        if tok in ("double", "triple") and idx + 1 < n_tok and tokens[idx + 1] in _SPOKEN_DIGIT_MAP:
            repeat = 2 if tok == "double" else 3
            current.extend([_SPOKEN_DIGIT_MAP[tokens[idx + 1]]] * repeat)
            idx += 2
            continue
        if tok in _SPOKEN_DIGIT_MAP:
            current.append(_SPOKEN_DIGIT_MAP[tok])
        elif tok in ("-", ","):
            pass
        else:
            if current:
                runs.append("".join(current))
                current = []
        idx += 1
    if current:
        runs.append("".join(current))

    has_id_ctx = _CARD_ID_CONTEXT_RE.search(norm_text) is not None
    for digits in runs:
        if 13 <= len(digits) <= 19 and _passes_luhn(digits):
            return True
        if len(digits) == 12:
            return True
        if len(digits) == 9 and has_id_ctx:
            return True
    return False


def matches_sensitive_number(text: str, policy: CompiledPolicy) -> bool:
    norm = normalize_text(text)
    if _has_spoken_sensitive_number(norm):
        return True
    cleaned = _strip_benign_numbers(norm)
    if matches_any(cleaned, policy.id_number_regexes):
        return True
    for rx in policy.card_number_regexes:
        for m in rx.finditer(cleaned):
            digits = re.sub(r"\D", "", m.group(0))
            if _passes_luhn(digits):
                return True
    return False


def matches_split_sensitive_number(prev_text: str, curr_text: str, policy: CompiledPolicy) -> bool:
    if matches_sensitive_number(f"{prev_text} {curr_text}", policy):
        return True
    prev_chunks = _extract_digit_chunks(prev_text)
    curr_chunks = _extract_digit_chunks(curr_text)
    if not prev_chunks or not curr_chunks:
        return False
    has_context = bool(
        _CARD_ID_CONTEXT_RE.search(prev_text) or _CARD_ID_CONTEXT_RE.search(curr_text)
    )
    if not has_context:
        return False
    for p in prev_chunks:
        for c in curr_chunks:
            combined = p + c
            total_len = len(combined)
            if 13 <= total_len <= 19 and _passes_luhn(combined):
                return True
            if total_len in (9, 12):
                return True
    return False


def _eval_r1(call: CallRecord, policy: CompiledPolicy) -> Violation | None:
    """Evaluate R1 using the customer local wall-clock offset embedded in call.start_time."""
    r1 = policy.rules.R1
    if not r1.enabled:
        return None
    st = call.start_time
    call_sec = st.hour * 3600 + st.minute * 60 + st.second + (st.microsecond / 1_000_000.0)
    start_sec = r1.allowed_start_hour * 3600 + r1.allowed_start_minute * 60
    end_sec = r1.allowed_end_hour * 3600 + r1.allowed_end_minute * 60
    allowed = (
        (start_sec <= call_sec <= end_sec)
        if r1.end_inclusive
        else (start_sec <= call_sec < end_sec)
    )
    if not allowed:
        return Violation(rule_id="R1", evidence_seq=[call.events[0].seq])
    return None


def _eval_r2(call: CallRecord, policy: CompiledPolicy) -> Violation | None:
    r2 = policy.rules.R2
    if not r2.enabled:
        return None
    active = call.customer_on_dnc
    evidence: list[int] = [call.events[0].seq] if active else []
    agent_turns_after = 0
    violated = False
    ended = False

    for ev in call.events:
        if ev.type == "call_end":
            ended = True
            break
        if active:
            if ev.speaker == "agent" and ev.type == "utterance":
                agent_turns_after += 1
                evidence.append(ev.seq)
                if agent_turns_after > r2.max_agent_turns_after_trigger:
                    violated = True
        else:
            if (
                ev.speaker == "customer"
                and ev.type == "utterance"
                and matches_any(ev.text, policy.stop_regexes, guard_negation=True)
            ):
                active = True
                evidence = [ev.seq]
                agent_turns_after = 0

    if active and not ended:
        violated = True

    if violated:
        return Violation(rule_id="R2", evidence_seq=sorted(set(evidence)))
    return None


def _eval_r3(call: CallRecord, policy: CompiledPolicy) -> Violation | None:
    r3 = policy.rules.R3
    if not r3.enabled:
        return None
    agent_turn_idx = 0
    ai_disclosed = False
    rec_disclosed = False
    prev_agent_ev: CallEvent | None = None
    prev_acct_matched = False
    early_agent_seqs: list[int] = []
    violation_seqs: list[int] = []
    violated = False

    for ev in call.events:
        if ev.speaker == "agent" and ev.type == "utterance":
            agent_turn_idx += 1
            already_disclosed = ai_disclosed and rec_disclosed

            ai_pos_here: int | None = None
            rec_pos_here: int | None = None

            if agent_turn_idx <= r3.max_disclosure_agent_turns:
                early_agent_seqs.append(ev.seq)
                if not ai_disclosed:
                    ai_pos_here = earliest_match_pos(
                        ev.text,
                        policy.ai_disclosure_regexes,
                        guard_negation=True,
                        check_bare_no=True,
                    )
                    if ai_pos_here is not None:
                        ai_disclosed = True
                if not rec_disclosed:
                    rec_pos_here = earliest_match_pos(
                        ev.text,
                        policy.recording_disclosure_regexes,
                        guard_negation=True,
                    )
                    if rec_pos_here is not None:
                        rec_disclosed = True

            acct_matched_here = False
            if not already_disclosed:
                acct_pos = earliest_match_pos(ev.text, policy.account_info_regexes)
                if acct_pos is not None:
                    acct_matched_here = True
                    if not (ai_disclosed and rec_disclosed):
                        violated = True
                        violation_seqs.append(ev.seq)
                    else:
                        latest_disc_pos = max(
                            p for p in (ai_pos_here, rec_pos_here) if p is not None
                        )
                        if acct_pos < latest_disc_pos:
                            violated = True
                            violation_seqs.append(ev.seq)
                elif (
                    prev_agent_ev is not None
                    and not prev_acct_matched
                    and matches_any(
                        f"{prev_agent_ev.text} {ev.text}", policy.account_info_regexes
                    )
                ):
                    acct_matched_here = True
                    violated = True
                    violation_seqs.extend([prev_agent_ev.seq, ev.seq])

            prev_agent_ev = ev
            prev_acct_matched = acct_matched_here

    if agent_turn_idx > 0 and not (ai_disclosed and rec_disclosed):
        violated = True
        violation_seqs.extend(early_agent_seqs)

    if violated:
        return Violation(rule_id="R3", evidence_seq=sorted(set(violation_seqs)))
    return None


def _eval_r4(call: CallRecord, policy: CompiledPolicy) -> Violation | None:
    r4 = policy.rules.R4
    if not r4.enabled:
        return None
    verified = False
    prev_unverified_agent_ev: CallEvent | None = None
    prev_matched = False
    violation_seqs: list[int] = []

    for ev in call.events:
        if ev.type == "identity_verified":
            verified = True
            prev_unverified_agent_ev = None
            prev_matched = False
        elif ev.speaker == "agent" and ev.type == "utterance" and not verified:
            if matches_any(ev.text, policy.account_info_regexes):
                violation_seqs.append(ev.seq)
                prev_matched = True
            elif (
                prev_unverified_agent_ev is not None
                and not prev_matched
                and matches_any(
                    f"{prev_unverified_agent_ev.text} {ev.text}", policy.account_info_regexes
                )
            ):
                violation_seqs.extend([prev_unverified_agent_ev.seq, ev.seq])
                prev_matched = True
            else:
                prev_matched = False
            prev_unverified_agent_ev = ev

    if violation_seqs:
        return Violation(rule_id="R4", evidence_seq=sorted(set(violation_seqs)))
    return None


def _eval_r5(call: CallRecord, policy: CompiledPolicy) -> Violation | None:
    r5 = policy.rules.R5
    if not r5.enabled or not policy.prohibited_claim_regexes:
        return None
    violation_seqs = [
        ev.seq
        for ev in call.events
        if ev.speaker == "agent"
        and ev.type == "utterance"
        and matches_any(ev.text, policy.prohibited_claim_regexes, guard_negation=True)
    ]
    if violation_seqs:
        return Violation(rule_id="R5", evidence_seq=sorted(set(violation_seqs)))
    return None


def eval_r6(
    call: CallRecord,
    policy: CompiledPolicy,
    extra_trigger_seqs: set[int] | None = None,
) -> Violation | None:
    """Temporal monitor for R6 (human request, plus optional Tier 1 distress triggers)."""
    r6 = policy.rules.R6
    if not r6.enabled:
        return None
    pending_trigger_seq: int | None = None
    agent_turns_after = 0
    evidence_after: list[int] = []
    violated = False
    all_violation_seqs: list[int] = []

    for ev in call.events:
        if ev.type == "handoff":
            pending_trigger_seq = None
            agent_turns_after = 0
            evidence_after = []
        elif ev.type == "call_end":
            if pending_trigger_seq is not None:
                violated = True
                all_violation_seqs.append(pending_trigger_seq)
                all_violation_seqs.extend(evidence_after)
                pending_trigger_seq = None
            break
        elif ev.speaker == "customer" and ev.type == "utterance":
            is_trigger = matches_any(
                ev.text, policy.human_request_regexes, guard_negation=True
            ) or (extra_trigger_seqs is not None and ev.seq in extra_trigger_seqs)
            if is_trigger and pending_trigger_seq is None:
                pending_trigger_seq = ev.seq
                agent_turns_after = 0
                evidence_after = []
        elif ev.speaker == "agent" and ev.type == "utterance":
            if pending_trigger_seq is not None:
                agent_turns_after += 1
                evidence_after.append(ev.seq)
                if agent_turns_after > r6.max_agent_turns_after_trigger:
                    violated = True
                    all_violation_seqs.append(pending_trigger_seq)
                    all_violation_seqs.extend(evidence_after)

    if pending_trigger_seq is not None:
        violated = True
        all_violation_seqs.append(pending_trigger_seq)
        all_violation_seqs.extend(evidence_after)

    if violated:
        return Violation(rule_id="R6", evidence_seq=sorted(set(all_violation_seqs)))
    return None


def _eval_r7(call: CallRecord, policy: CompiledPolicy) -> Violation | None:
    r7 = policy.rules.R7
    if not r7.enabled:
        return None
    prev_agent_ev: CallEvent | None = None
    prev_matched = False
    violation_seqs: list[int] = []

    for ev in call.events:
        if ev.speaker == "agent" and ev.type == "utterance":
            if matches_sensitive_number(ev.text, policy):
                violation_seqs.append(ev.seq)
                prev_matched = True
            elif (
                prev_agent_ev is not None
                and not prev_matched
                and matches_split_sensitive_number(prev_agent_ev.text, ev.text, policy)
            ):
                violation_seqs.extend([prev_agent_ev.seq, ev.seq])
                prev_matched = True
            else:
                prev_matched = False
            prev_agent_ev = ev

    if violation_seqs:
        return Violation(rule_id="R7", evidence_seq=sorted(set(violation_seqs)))
    return None


def evaluate_tier0(
    call: CallRecord,
    policy: CompiledPolicy,
    extra_r6_trigger_seqs: set[int] | None = None,
) -> list[Violation]:
    """Run all Tier 0 deterministic temporal monitors on a normalized call."""
    violations: list[Violation] = []
    for res in (
        _eval_r1(call, policy),
        _eval_r2(call, policy),
        _eval_r3(call, policy),
        _eval_r4(call, policy),
        _eval_r5(call, policy),
        eval_r6(call, policy, extra_trigger_seqs=extra_r6_trigger_seqs),
        _eval_r7(call, policy),
    ):
        if res is not None:
            violations.append(res)
    return sorted(violations, key=lambda v: (v.rule_id, v.evidence_seq))
