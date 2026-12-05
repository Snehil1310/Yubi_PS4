from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from src.monitors.tier0 import evaluate_tier0
from src.policies.loader import PolicyLoader
from src.schema import CallEvent, CallRecord

POLICY = PolicyLoader().get_policy()


def _make_r2_call(customer_text: str) -> CallRecord:
    base = datetime.fromisoformat("2026-12-05T11:00:00-05:00")
    specs = [
        ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
        ("customer", "utterance", customer_text),
        ("agent", "utterance", "Can you confirm your zip code?"),
        ("agent", "utterance", "Let me also check your date of birth."),
        ("agent", "utterance", "Thank you, goodbye."),
        ("system", "call_end", ""),
    ]
    events = [
        CallEvent(
            seq=i,
            ts=base + timedelta(seconds=(i + 1) * 3),
            speaker=sp,  # type: ignore[arg-type]
            type=tp,  # type: ignore[arg-type]
            text=txt,
            asr_confidence=0.95 if tp == "utterance" else 1.0,
        )
        for i, (sp, tp, txt) in enumerate(specs)
    ]
    return CallRecord(
        call_id="r2-boundary-batch",
        start_time=base,
        customer_on_dnc=False,
        events=events,
    )


_R2_HARD_NEGATIVES = [
    ("r2_hn1_dont_call_that_missed_payment", "Please don't call that a missed payment yet, I mailed it."),
    ("r2_hn2_do_not_call_out_name", "Do not call out my middle name on speaker please."),
    ("r2_hn3_leave_fee_alone", "Can you leave that late fee alone while I check with my bank?"),
    ("r2_hn4_dont_contact_sister", "Don't contact my sister, just call me back tomorrow afternoon."),
    ("r2_hn5_take_off_late_status", "Can you take my account off the late list once this clears?"),
    ("r2_hn6_never_ring_doorbell", "I never ring the bell, I just pay online every month."),
]

_R2_POSITIVES = [
    ("r2_pos1_do_not_phone_me", "Do not phone me at this number."),
    ("r2_pos2_dont_contact_me_anymore", "Please don't contact me anymore."),
    ("r2_pos3_leave_me_alone", "Leave me alone and hang up."),
    ("r2_pos4_take_me_off_your_list", "Take me off your list right now."),
    ("r2_pos5_remove_my_number", "Remove my number from your call queue."),
    ("r2_pos6_stop_calling_us", "Stop calling us back about this."),
]


@pytest.mark.parametrize(("name", "customer_text"), _R2_HARD_NEGATIVES)
def test_r2_new_hard_negatives(name: str, customer_text: str) -> None:
    viols = evaluate_tier0(_make_r2_call(customer_text), POLICY)
    assert viols == [], f"{name} unexpectedly violated: {viols}"


@pytest.mark.parametrize(("name", "customer_text"), _R2_POSITIVES)
def test_r2_new_positives(name: str, customer_text: str) -> None:
    viols = evaluate_tier0(_make_r2_call(customer_text), POLICY)
    assert [v.rule_id for v in viols] == ["R2"], f"{name} got {viols}"
