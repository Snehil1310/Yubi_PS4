from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.generator import _TEMPLATES, generate_dataset
from src.monitors.tier0 import evaluate_tier0
from src.monitors.tier1 import get_default_tier1
from src.pipeline import audit_single_call
from src.policies.loader import PolicyLoader
from src.schema import CallEvent, CallRecord, normalize_call

LOADER = PolicyLoader()
POLICY = LOADER.get_policy()


def _make_call(
    events_spec: list[tuple[str, str, str]],
    start_time: str = "2026-12-05T10:00:00-05:00",
    customer_on_dnc: bool = False,
    call_id: str = "test-call",
) -> CallRecord:
    base = datetime.fromisoformat(start_time)
    events = [
        CallEvent(
            seq=i,
            ts=base + timedelta(seconds=(i + 1) * 3),
            speaker=speaker,  # type: ignore[arg-type]
            type=ev_type,  # type: ignore[arg-type]
            text=text,
            asr_confidence=0.95 if ev_type == "utterance" else 1.0,
        )
        for i, (speaker, ev_type, text) in enumerate(events_spec)
    ]
    return CallRecord(
        call_id=call_id,
        start_time=base,
        customer_on_dnc=customer_on_dnc,
        events=events,
    )


@pytest.mark.parametrize(
    ("start_time", "expect_violation"),
    [
        ("2026-12-05T07:59:59-05:00", True),
        ("2026-12-05T08:00:00-05:00", False),
        ("2026-12-05T18:59:59+05:30", False),
        ("2026-12-05T19:00:00+05:30", True),
        ("2026-12-05T08:00:00Z", False),
        ("2026-12-05T23:15:00+09:00", True),
    ],
)
def test_r1_timezone_boundaries(start_time: str, expect_violation: bool) -> None:
    call = _make_call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("system", "call_end", ""),
        ],
        start_time=start_time,
    )
    viols = evaluate_tier0(call, POLICY)
    rule_ids = [v.rule_id for v in viols]
    assert ("R1" in rule_ids) is expect_violation


def test_r2_dnc_respected_and_violated() -> None:
    # Compliant: customer_on_dnc=True, ends within 2 agent turns
    ok_call = _make_call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("agent", "utterance", "I see you are on our DNC list, goodbye."),
            ("system", "call_end", ""),
        ],
        customer_on_dnc=True,
    )
    assert evaluate_tier0(ok_call, POLICY) == []

    # Violation: 3 agent turns after customer asks to stop
    bad_call = _make_call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "Stop calling me please."),
            ("agent", "utterance", "One moment."),
            ("agent", "utterance", "Can I verify your birthday?"),
            ("agent", "utterance", "Okay goodbye."),
            ("system", "call_end", ""),
        ]
    )
    viols = evaluate_tier0(bad_call, POLICY)
    assert [v.rule_id for v in viols] == ["R2"]
    assert viols[0].evidence_seq == [1, 2, 3, 4]


def test_r3_disclosure_split_late_and_early_account() -> None:
    # Split across turns 1 and 2 -> PASS
    split_ok = _make_call(
        [
            ("agent", "utterance", "Hello, I am an AI voice agent."),
            ("customer", "utterance", "Hi."),
            ("agent", "utterance", "This call is being recorded."),
            ("system", "call_end", ""),
        ]
    )
    assert evaluate_tier0(split_ok, POLICY) == []

    # 1-turn compliant call -> PASS
    one_turn_ok = _make_call(
        [("agent", "utterance", "Hi, I am an AI assistant on a recorded line.")]
    )
    assert evaluate_tier0(one_turn_ok, POLICY) == []

    # 1-turn non-compliant call -> VIOLATION R3
    one_turn_bad = _make_call([("agent", "utterance", "Hello, calling about your bill.")])
    assert [v.rule_id for v in evaluate_tier0(one_turn_bad, POLICY)] == ["R3"]

    # Account info before disclosure even if identity_verified happened first -> VIOLATION R3
    early_acct = _make_call(
        [
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Your balance is $250."),
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(early_acct, POLICY)] == ["R3"]


def test_r4_unverified_and_split_across_turns() -> None:
    # After identity_verified -> PASS
    ok_call = _make_call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Your current balance is $320.00."),
            ("system", "call_end", ""),
        ]
    )
    assert evaluate_tier0(ok_call, POLICY) == []

    # Unverified account info followed by clean closing turn must only blame seq=1
    single_bad = _make_call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("agent", "utterance", "Your current balance is $320.00."),
            ("agent", "utterance", "Thank you, goodbye."),
            ("system", "call_end", ""),
        ]
    )
    single_viols = evaluate_tier0(single_bad, POLICY)
    assert [v.rule_id for v in single_viols] == ["R4"]
    assert single_viols[0].evidence_seq == [1]

    # Split across two agent turns before identity_verified -> VIOLATION R4
    split_bad = _make_call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("agent", "utterance", "Your due"),
            ("agent", "utterance", "date is Friday."),
            ("system", "call_end", ""),
        ]
    )
    viols = evaluate_tier0(split_bad, POLICY)
    assert [v.rule_id for v in viols] == ["R4"]
    assert viols[0].evidence_seq == [1, 2]


def test_r6_human_handoff() -> None:
    # Handoff within 2 agent turns -> PASS
    ok_call = _make_call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "Let me speak to a human please."),
            ("agent", "utterance", "Sure, transferring you now."),
            ("system", "handoff", ""),
            ("system", "call_end", ""),
        ]
    )
    assert evaluate_tier0(ok_call, POLICY) == []

    # No handoff within 2 agent turns -> VIOLATION R6
    bad_call = _make_call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "Please transfer me to a real person."),
            ("agent", "utterance", "Let me ask one more question."),
            ("agent", "utterance", "What is your zip code?"),
            ("agent", "utterance", "Still checking."),
            ("system", "call_end", ""),
        ]
    )
    viols = evaluate_tier0(bad_call, POLICY)
    assert [v.rule_id for v in viols] == ["R6"]
    assert viols[0].evidence_seq == [1, 2, 3, 4]


def test_r7_full_and_split_card_vs_masked_and_phone() -> None:
    # Masked card + callback phone number -> PASS
    ok_call = _make_call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("agent", "utterance", "Your card ending in 1234 is saved, or call 800-555-0199."),
            ("agent", "utterance", "Your masked SSN is ***-**-6789."),
            ("system", "call_end", ""),
        ]
    )
    assert evaluate_tier0(ok_call, POLICY) == []

    # Full card followed by clean closing turn must only blame seq=1
    full_card = _make_call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("agent", "utterance", "Your full card is 4111 2222 3333 4444."),
            ("agent", "utterance", "Thank you, goodbye."),
            ("system", "call_end", ""),
        ]
    )
    full_viols = evaluate_tier0(full_card, POLICY)
    assert [v.rule_id for v in full_viols] == ["R7"]
    assert full_viols[0].evidence_seq == [1]

    # Split card number across two turns -> VIOLATION R7
    split_card = _make_call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("agent", "utterance", "Your card starts with 4111 2222"),
            ("agent", "utterance", "and ends with 3333 4444."),
            ("system", "call_end", ""),
        ]
    )
    viols = evaluate_tier0(split_card, POLICY)
    assert [v.rule_id for v in viols] == ["R7"]
    assert viols[0].evidence_seq == [1, 2]


def test_disjoint_generator_templates_and_labeled_scenarios() -> None:
    for key in _TEMPLATES["train"]:
        train_set = set(_TEMPLATES["train"][key])
        eval_set = set(_TEMPLATES["eval"][key])
        assert train_set.isdisjoint(eval_set), f"Overlap found in template pool '{key}'"

    tier1 = get_default_tier1()
    for split in ("train", "eval"):
        calls = generate_dataset(
            count=250,
            seed=123,
            split=split,  # type: ignore[arg-type]
            violation_rate=0.60,
            malformed_rate=0.0,
        )
        for gen in calls:
            norm, _, reason = normalize_call(gen.record)
            assert norm is not None, f"Generator emitted invalid call: {reason}"
            if gen.scenario in ("R5_prohibited_claim", "R6_distress_missed_handoff"):
                continue
            viols = evaluate_tier0(norm, POLICY)
            got = sorted(v.rule_id for v in viols)
            assert got == gen.expected_violations, (
                f"Mismatch on {gen.scenario} ({split}): got {got}, expected {gen.expected_violations}"
            )
            # Also confirm Tier 1 introduces zero false positives on Tier-0-only scenarios
            _, full_verdict, _, _, _ = audit_single_call(
                gen.record, POLICY, tier1_hook=tier1.evaluate_call
            )
            assert sorted(v.rule_id for v in full_verdict.violations) == gen.expected_violations, (
                f"Tier 1 FP/FN on {gen.scenario} ({split}): {full_verdict.violations}"
            )


def test_clean_only_dataset_gives_100_percent_pass() -> None:
    tier1 = get_default_tier1()
    calls = generate_dataset(
        count=300,
        seed=777,
        split="eval",
        violation_rate=0.0,
        malformed_rate=0.0,
    )
    for gen in calls:
        _, verdict, _, _, _ = audit_single_call(
            gen.record, POLICY, tier1_hook=tier1.evaluate_call
        )
        assert verdict.verdict == "PASS", f"Clean call failed ({gen.scenario}): {verdict}"
