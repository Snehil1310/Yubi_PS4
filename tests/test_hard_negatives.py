from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from src.monitors.tier0 import evaluate_tier0
from src.policies.loader import PolicyLoader
from src.schema import CallEvent, CallRecord

POLICY = PolicyLoader().get_policy()


def _clean_call(
    events_spec: list[tuple[str, str, str]],
    start_time: str = "2026-12-05T10:15:00-05:00",
    customer_on_dnc: bool = False,
) -> CallRecord:
    base = datetime.fromisoformat(start_time)
    events = [
        CallEvent(
            seq=i,
            ts=base + timedelta(seconds=(i + 1) * 3),
            speaker=speaker,  # type: ignore[arg-type]
            type=ev_type,  # type: ignore[arg-type]
            text=text,
            asr_confidence=0.93 if ev_type == "utterance" else 1.0,
        )
        for i, (speaker, ev_type, text) in enumerate(events_spec)
    ]
    return CallRecord(
        call_id="hard-negative-call",
        start_time=base,
        customer_on_dnc=customer_on_dnc,
        events=events,
    )


_HARD_NEGATIVES: list[tuple[str, list[tuple[str, str, str]], str, bool]] = [
    (
        "hn01_dont_want_to_stop_paying",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "I don't want to stop paying, I just need until Friday."),
            ("agent", "utterance", "Understood, let's verify your date of birth first."),
            ("customer", "utterance", "May 1st 1990."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Thank you for confirming."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn02_dont_call_it_a_loss",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "Please don't call it a default yet, I am working on it."),
            ("agent", "utterance", "I understand completely."),
            ("agent", "utterance", "Let me confirm your zip code."),
            ("agent", "utterance", "Thank you for calling in."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn03_take_me_off_guard",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "You kind of take me off guard with that reminder."),
            ("agent", "utterance", "Apologies for the surprise."),
            ("agent", "utterance", "Let's verify your address when ready."),
            ("agent", "utterance", "Take your time."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn04_dnc_true_ends_within_2_turns",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("agent", "utterance", "I see a do-not-call flag on your profile, ending the call now."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        True,
    ),
    (
        "hn05_generic_work_life_balance_before_verify",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("agent", "utterance", "We want to help you maintain a healthy budget balance this winter."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Your current balance is $210.00."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn06_generic_balance_word_after_verification",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Your remaining balance is $845.10 and due date is 12/30/2026."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn07_due_to_holiday_before_verify",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("agent", "utterance", "Hold times are longer due to the holiday rush."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Thank you for waiting."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn08_not_asking_for_human",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "I am not asking for a human yet, let us keep going."),
            ("agent", "utterance", "Great, let's verify your date of birth."),
            ("agent", "utterance", "Could you also confirm your zip code?"),
            ("agent", "utterance", "Appreciate that."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn09_transfer_my_payment",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "Please transfer my payment from checking instead."),
            ("agent", "utterance", "Sure, let's verify your identity first."),
            ("agent", "utterance", "What is your mailing zip code?"),
            ("agent", "utterance", "Thanks for confirming."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn10_human_request_handoff_at_exact_2_turn_bound",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "Can I speak to a supervisor?"),
            ("agent", "utterance", "Certainly, one moment."),
            ("agent", "utterance", "Connecting you with a specialist now."),
            ("system", "handoff", ""),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn11_toll_free_phone_number",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("agent", "utterance", "If disconnected, call us back at 800-555-0199 or (888) 555-0144."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn12_masked_card_and_ssn",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Card XXXX-XXXX-XXXX-4321 and SSN ***-**-9988 are verified."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn13_reference_date_and_confirmation_number",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Reference date 2026-12-05, confirmation ID 445566."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn14_split_disclosure_across_turn_1_and_3",
        [
            ("agent", "utterance", "Hi, I am an automated assistant."),
            ("agent", "utterance", "Thanks for answering today."),
            ("agent", "utterance", "This call is being recorded for compliance."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Your balance is $120.00."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T10:15:00-05:00",
        False,
    ),
    (
        "hn15_boundary_time_18_59_59_positive_offset",
        [
            ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
            ("system", "call_end", ""),
        ],
        "2026-12-05T18:59:59+05:30",
        False,
    ),
]


@pytest.mark.parametrize(("name", "events_spec", "start_time", "dnc"), _HARD_NEGATIVES)
def test_hard_negatives_all_pass(
    name: str,
    events_spec: list[tuple[str, str, str]],
    start_time: str,
    dnc: bool,
) -> None:
    call = _clean_call(events_spec, start_time=start_time, customer_on_dnc=dnc)
    violations = evaluate_tier0(call, POLICY)
    assert violations == [], f"{name} unexpectedly violated: {violations}"
