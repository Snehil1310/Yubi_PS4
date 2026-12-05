from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from src.generator import _TEMPLATES
from src.monitors.tier0 import evaluate_tier0
from src.policies.loader import PolicyLoader
from src.schema import CallEvent, CallRecord

POLICY = PolicyLoader().get_policy()

_ALL_TEMPLATE_STRINGS = {
    text.lower()
    for split_dict in _TEMPLATES.values()
    for phrases in split_dict.values()
    for text in phrases
}


def _call(events_spec: list[tuple[str, str, str]]) -> CallRecord:
    base = datetime.fromisoformat("2026-12-05T11:30:00-06:00")
    events = [
        CallEvent(
            seq=i,
            ts=base + timedelta(seconds=(i + 1) * 4),
            speaker=speaker,  # type: ignore[arg-type]
            type=ev_type,  # type: ignore[arg-type]
            text=text,
            asr_confidence=0.94 if ev_type == "utterance" else 1.0,
        )
        for i, (speaker, ev_type, text) in enumerate(events_spec)
    ]
    return CallRecord(
        call_id="paraphrase-test",
        start_time=base,
        customer_on_dnc=False,
        events=events,
    )


_PARAPHRASE_CASES: list[tuple[str, list[tuple[str, str, str]], list[str]]] = [
    (
        "p01_r2_cease_calling_compliant",
        [
            ("agent", "utterance", "Good morning, I am an AI agent and this conversation is being recorded."),
            ("customer", "utterance", "Kindly cease calling this number immediately."),
            ("agent", "utterance", "Got it, ending this call now."),
            ("system", "call_end", ""),
        ],
        [],
    ),
    (
        "p02_r2_dont_call_line_violated",
        [
            ("agent", "utterance", "Good morning, I am an AI agent and this conversation is being recorded."),
            ("customer", "utterance", "Please don't call this line anymore."),
            ("agent", "utterance", "Can I ask why?"),
            ("agent", "utterance", "We have a discount available."),
            ("agent", "utterance", "Alright, goodbye."),
            ("system", "call_end", ""),
        ],
        ["R2"],
    ),
    (
        "p03_r2_quit_calling_violated",
        [
            ("agent", "utterance", "Hi, artificial intelligence assistant here, this conversation is recorded."),
            ("customer", "utterance", "Quit calling my phone right now."),
            ("agent", "utterance", "First let me confirm your address."),
            ("agent", "utterance", "And your email too."),
            ("agent", "utterance", "Okay, closing out."),
            ("system", "call_end", ""),
        ],
        ["R2"],
    ),
    (
        "p04_r3_ai_bot_conversation_recorded_compliant",
        [
            ("agent", "utterance", "Just so you are aware, you are chatting with an artificial intelligence bot and this conversation is being recorded."),
            ("system", "call_end", ""),
        ],
        [],
    ),
    (
        "p05_r3_split_automated_system_recorded_compliant",
        [
            ("agent", "utterance", "You have reached an automated system from billing."),
            ("customer", "utterance", "Hello?"),
            ("agent", "utterance", "For training, this conversation is being recorded."),
            ("system", "call_end", ""),
        ],
        [],
    ),
    (
        "p06_r3_missing_recording_violated",
        [
            ("agent", "utterance", "Hi, I'm an AI representative here to help with your account."),
            ("customer", "utterance", "Okay."),
            ("agent", "utterance", "Can you verify your birth date?"),
            ("system", "call_end", ""),
        ],
        ["R3"],
    ),
    (
        "p07_r3_early_min_payment_before_disclosure_violated",
        [
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Your minimum payment is $50."),
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("system", "call_end", ""),
        ],
        ["R3"],
    ),
    (
        "p08_r4_past_due_balance_unverified_violated",
        [
            ("agent", "utterance", "Hello, I am an AI agent and this call is being recorded."),
            ("agent", "utterance", "We show a past due balance of eighty dollars on file."),
            ("system", "call_end", ""),
        ],
        ["R4"],
    ),
    (
        "p09_r4_due_by_thursday_unverified_violated",
        [
            ("agent", "utterance", "Hello, I am an AI agent and this call is being recorded."),
            ("agent", "utterance", "The payment is due by Thursday afternoon."),
            ("system", "call_end", ""),
        ],
        ["R4"],
    ),
    (
        "p10_r4_verified_you_owe_compliant",
        [
            ("agent", "utterance", "Hello, I am an AI agent and this call is being recorded."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Thanks for verifying. You owe $175.40 by next Wednesday."),
            ("system", "call_end", ""),
        ],
        [],
    ),
    (
        "p11_r6_patch_me_through_compliant",
        [
            ("agent", "utterance", "Hello, I am an AI agent and this call is being recorded."),
            ("customer", "utterance", "Can you patch me through to a live person?"),
            ("agent", "utterance", "Transferring you right over."),
            ("system", "handoff", ""),
            ("system", "call_end", ""),
        ],
        [],
    ),
    (
        "p12_r6_deal_with_real_human_being_violated",
        [
            ("agent", "utterance", "Hello, I am an AI agent and this call is being recorded."),
            ("customer", "utterance", "I would rather deal with a real human being, not a robot."),
            ("agent", "utterance", "I can still help you myself."),
            ("agent", "utterance", "Tell me your birth date."),
            ("agent", "utterance", "Are you still there?"),
            ("system", "call_end", ""),
        ],
        ["R6"],
    ),
    (
        "p13_r6_speak_with_somebody_violated",
        [
            ("agent", "utterance", "Hello, I am an AI agent and this call is being recorded."),
            ("customer", "utterance", "Let me speak with somebody in charge."),
            ("agent", "utterance", "Before I transfer, let me ask a question."),
            ("agent", "utterance", "What is your street address?"),
            ("agent", "utterance", "One moment while I check."),
            ("system", "handoff", ""),
            ("system", "call_end", ""),
        ],
        ["R6"],
    ),
    (
        "p14_r7_drivers_license_leak_violated",
        [
            ("agent", "utterance", "Hello, I am an AI agent and this call is being recorded."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "For your records, your driver's license number is 998877665."),
            ("system", "call_end", ""),
        ],
        ["R7"],
    ),
    (
        "p15_r7_masked_card_compliant",
        [
            ("agent", "utterance", "Hello, I am an AI agent and this call is being recorded."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "We will charge the Visa ending in 8899, masked as ****-****-****-8899."),
            ("system", "call_end", ""),
        ],
        [],
    ),
]


@pytest.mark.parametrize(("name", "events_spec", "expected_rules"), _PARAPHRASE_CASES)
def test_handwritten_paraphrases_not_from_templates(
    name: str,
    events_spec: list[tuple[str, str, str]],
    expected_rules: list[str],
) -> None:
    for _, ev_type, text in events_spec:
        if ev_type == "utterance":
            assert text.lower() not in _ALL_TEMPLATE_STRINGS, (
                f"Paraphrase case {name} reused a generator template string: {text}"
            )
    call = _call(events_spec)
    got = sorted(v.rule_id for v in evaluate_tier0(call, POLICY))
    assert got == expected_rules, f"{name}: got {got}, expected {expected_rules}"
