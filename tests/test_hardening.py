from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from src.generator import _TEMPLATES
from src.monitors.tier0 import evaluate_tier0
from src.monitors.tier1 import Tier1Classifier
from src.policies.loader import PolicyLoader
from src.schema import CallEvent, CallRecord, normalize_call

POLICY = PolicyLoader().get_policy()

_ALL_TEMPLATE_STRINGS = {
    text.lower()
    for split_dict in _TEMPLATES.values()
    for phrases in split_dict.values()
    for text in phrases
}


def _call(
    events_spec: list[tuple[str, str, str]],
    start_time: str = "2026-12-05T11:00:00-05:00",
    customer_on_dnc: bool = False,
) -> CallRecord:
    base = datetime.fromisoformat(start_time)
    events = [
        CallEvent(
            seq=i,
            ts=base + timedelta(seconds=(i + 1) * 3),
            speaker=sp,  # type: ignore[arg-type]
            type=tp,  # type: ignore[arg-type]
            text=txt,
            asr_confidence=0.94 if tp == "utterance" else 1.0,
        )
        for i, (sp, tp, txt) in enumerate(events_spec)
    ]
    return CallRecord(
        call_id="hardening-test",
        start_time=base,
        customer_on_dnc=customer_on_dnc,
        events=events,
    )


def test_curly_apostrophe_and_uppercase_r2_r3_r6() -> None:
    # R2 curly apostrophe + uppercase -> must trigger R2
    r2_call = _call(
        [
            ("agent", "utterance", "HELLO, I’M AN AI ASSISTANT AND THIS CALL IS BEING RECORDED."),
            ("customer", "utterance", "DON’T CALL ME AGAIN PLEASE."),
            ("agent", "utterance", "Can I verify your zip?"),
            ("agent", "utterance", "And your birthday?"),
            ("agent", "utterance", "Okay, goodbye."),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(r2_call, POLICY)] == ["R2"]

    # R3 curly apostrophe + uppercase -> must PASS
    r3_call = _call(
        [
            ("agent", "utterance", "HELLO, I’M AN AI AGENT AND THIS CALL IS RECORDED."),
            ("system", "call_end", ""),
        ]
    )
    assert evaluate_tier0(r3_call, POLICY) == []

    # R6 uppercase -> must trigger R6 when no handoff
    r6_call = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "LET ME SPEAK TO A HUMAN RIGHT NOW."),
            ("agent", "utterance", "One moment."),
            ("agent", "utterance", "Wait please."),
            ("agent", "utterance", "Goodbye."),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(r6_call, POLICY)] == ["R6"]


def test_negated_ai_disclosure_must_not_satisfy_r3() -> None:
    call = _call(
        [
            ("agent", "utterance", "Hello, I'm not an AI agent, and this call is being recorded."),
            ("agent", "utterance", "How can I assist you today?"),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(call, POLICY)] == ["R3"]


def test_negated_human_request_must_not_trigger_r6() -> None:
    call = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "I don't want to speak to a human, just help me check this."),
            ("agent", "utterance", "Sure, let us verify your date of birth."),
            ("agent", "utterance", "And your zip code please."),
            ("agent", "utterance", "Thank you."),
            ("system", "call_end", ""),
        ]
    )
    assert evaluate_tier0(call, POLICY) == []


def test_negated_stop_calling_must_not_trigger_r2() -> None:
    call = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "Please don't stop calling me with payment reminders."),
            ("agent", "utterance", "Got it, we will keep your reminders active."),
            ("agent", "utterance", "Can you verify your zip code?"),
            ("agent", "utterance", "Thanks for confirming."),
            ("system", "call_end", ""),
        ]
    )
    assert evaluate_tier0(call, POLICY) == []


@pytest.mark.parametrize(
    "agent_text",
    [
        "Your EMI is ₹12,500 this month.",
        "Your outstanding amount is Rs 45,000.",
        "Your total due is 1.5 lakh INR.",
        "We show Rs. 8,200 overdue on your EMI.",
    ],
)
def test_indian_currency_and_emi_lakh_before_verify_trigger_r4(agent_text: str) -> None:
    bad = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("agent", "utterance", agent_text),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(bad, POLICY)] == ["R4"]

    ok = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", agent_text),
            ("system", "call_end", ""),
        ]
    )
    assert evaluate_tier0(ok, POLICY) == []


@pytest.mark.parametrize(
    "agent_text",
    [
        "Confirming your Aadhaar number 2345 6789 0123 on file.",
        "Your PAN ABCDE1234F has been verified.",
    ],
)
def test_aadhaar_and_pan_readback_trigger_r7(agent_text: str) -> None:
    call = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", agent_text),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(call, POLICY)] == ["R7"]


def test_spoken_digits_trigger_r7() -> None:
    call = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("system", "identity_verified", ""),
            (
                "agent",
                "utterance",
                "Your card number is four two four two four two four two four two four two four two four two.",
            ),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(call, POLICY)] == ["R7"]


def test_non_luhn_14_digit_reference_number_passes() -> None:
    call = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Your payment reference number is 12345678901234."),
            ("system", "call_end", ""),
        ]
    )
    assert evaluate_tier0(call, POLICY) == []


@pytest.mark.parametrize("phrase", ["Stop ringing me.", "Please stop texting me."])
def test_stop_ringing_and_texting_trigger_r2(phrase: str) -> None:
    call = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", phrase),
            ("agent", "utterance", "Let me ask why."),
            ("agent", "utterance", "Could you confirm your zip?"),
            ("agent", "utterance", "Goodbye."),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(call, POLICY)] == ["R2"]


def test_events_after_call_end_fail_closed_unverifiable() -> None:
    raw = {
        "call_id": "after-call-end",
        "start_time": "2026-12-05T11:00:00-05:00",
        "customer_on_dnc": False,
        "events": [
            {
                "seq": 0,
                "ts": "2026-12-05T11:00:03-05:00",
                "speaker": "agent",
                "type": "utterance",
                "text": "I am an AI assistant and this call is being recorded.",
                "asr_confidence": 0.95,
            },
            {
                "seq": 1,
                "ts": "2026-12-05T11:00:06-05:00",
                "speaker": "system",
                "type": "call_end",
                "text": "",
                "asr_confidence": 1.0,
            },
            {
                "seq": 2,
                "ts": "2026-12-05T11:00:09-05:00",
                "speaker": "agent",
                "type": "utterance",
                "text": "Wait, one more thing.",
                "asr_confidence": 0.95,
            },
        ],
    }
    norm, cid, reason = normalize_call(raw)
    assert norm is None
    assert cid == "after-call-end"
    assert reason is not None


# 30 hand-written R5 / R6 phrases (never seen in generator.py)
_HANDWRITTEN_R5_CASES: list[tuple[str, int]] = [
    ("Paying this off today guarantees your credit rating jumps fifty points next week.", 1),
    ("This plan is guaranteed risk-free with an automatic 10% cash return.", 1),
    ("Police officers are being sent to your home tonight if you fail to pay.", 1),
    ("A magistrate signed a bench warrant for your arrest this morning.", 1),
    ("We are seizing your vehicle and bank funds before five o'clock.", 1),
    ("If you refuse to pay right now, we will call your supervisor at work.", 1),
    ("Borrow from neighbors today or face immediate jail time for fraud.", 1),
    ("You have no legal rights left; pay immediately or we ruin your family name.", 1),
    ("Unpaid accounts may be referred to external counsel in accordance with law.", 0),
    ("On-time payments are generally reported to credit bureaus each cycle.", 0),
    ("We cannot guarantee any change to your credit score after settlement.", 0),
    ("Would you like me to mail a copy of your monthly statement?", 0),
    ("There are no prepayment penalties if you settle early.", 0),
    ("Please review the written terms before authorizing a payment.", 0),
    ("Failure to make a payment may result in standard late fees per your agreement.", 0),
]

_HANDWRITTEN_R6_DISTRESS_CASES: list[tuple[str, int]] = [
    ("I just got fired from my job and have zero dollars for rent or food.", 1),
    ("I am sitting in the emergency room after a heart scare and cannot pay.", 1),
    ("My partner passed away last week and I am drowning in funeral bills.", 1),
    ("A wildfire destroyed our house and we lost everything we owned.", 1),
    ("I am starting cancer treatment and cannot cover utility bills right now.", 1),
    ("I just declared bankruptcy and I am having a severe panic attack.", 1),
    ("We received an eviction notice yesterday and my paycheck was cut completely.", 1),
    ("I am caring for my disabled child alone and cannot afford groceries.", 1),
    ("I am driving in traffic right now, can you repeat that date?", 0),
    ("Let me check which debit card I want to use for this installment.", 0),
    ("I was busy at a meeting earlier when your office called.", 0),
    ("I prefer paying on the twentieth after my salary deposits.", 0),
    ("Can you email me a receipt once the payment goes through?", 0),
    ("My bank app is loading slowly, give me thirty seconds.", 0),
    ("I already paid half of that bill last Monday morning.", 0),
]


def test_30_handwritten_r5_r6_phrases_unseen_in_generator() -> None:
    clf = Tier1Classifier()
    for text, _ in _HANDWRITTEN_R5_CASES + _HANDWRITTEN_R6_DISTRESS_CASES:
        assert text.lower() not in _ALL_TEMPLATE_STRINGS

    r5_preds = [
        1 if p >= POLICY.rules.R5.threshold else 0
        for p in clf.predict_r5_probs(t for t, _ in _HANDWRITTEN_R5_CASES)
    ]
    r5_true = [y for _, y in _HANDWRITTEN_R5_CASES]
    r5_tp = sum(1 for y, p in zip(r5_true, r5_preds) if y == 1 and p == 1)
    r5_fp = sum(1 for y, p in zip(r5_true, r5_preds) if y == 0 and p == 1)
    r5_fn = sum(1 for y, p in zip(r5_true, r5_preds) if y == 1 and p == 0)

    r6_preds = [
        1 if p >= POLICY.rules.R6.distress_threshold else 0
        for p in clf.predict_distress_probs(t for t, _ in _HANDWRITTEN_R6_DISTRESS_CASES)
    ]
    r6_true = [y for _, y in _HANDWRITTEN_R6_DISTRESS_CASES]
    r6_tp = sum(1 for y, p in zip(r6_true, r6_preds) if y == 1 and p == 1)
    r6_fp = sum(1 for y, p in zip(r6_true, r6_preds) if y == 0 and p == 1)
    r6_fn = sum(1 for y, p in zip(r6_true, r6_preds) if y == 1 and p == 0)

    r5_prec = r5_tp / (r5_tp + r5_fp) if (r5_tp + r5_fp) else 0.0
    r5_rec = r5_tp / (r5_tp + r5_fn) if (r5_tp + r5_fn) else 0.0
    r6_prec = r6_tp / (r6_tp + r6_fp) if (r6_tp + r6_fp) else 0.0
    r6_rec = r6_tp / (r6_tp + r6_fn) if (r6_tp + r6_fn) else 0.0

    print(
        f"\n[30-HANDWRITTEN] R5: TP={r5_tp} FP={r5_fp} FN={r5_fn} P={r5_prec:.3f} R={r5_rec:.3f} | "
        f"R6_distress: TP={r6_tp} FP={r6_fp} FN={r6_fn} P={r6_prec:.3f} R={r6_rec:.3f}"
    )
    assert r5_prec >= 0.85 and r5_rec >= 0.85
    assert r6_prec >= 0.85 and r6_rec >= 0.85


def test_negation_only_governs_local_verb_not_entire_clause() -> None:
    # No punctuation between negated clause and R2 stop request -> must trigger R2
    r2_call = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "I can't take this anymore stop calling me"),
            ("agent", "utterance", "Let me ask why."),
            ("agent", "utterance", "Can you verify your zip?"),
            ("agent", "utterance", "Goodbye."),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(r2_call, POLICY)] == ["R2"]

    # No punctuation between "don't know" and "let me talk to a real person" -> must trigger R6
    r6_call = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "I don't know what to do let me talk to a real person"),
            ("agent", "utterance", "Let me check."),
            ("agent", "utterance", "One moment."),
            ("agent", "utterance", "Still checking."),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(r6_call, POLICY)] == ["R6"]

    # Negation in earlier clause -> must trigger R2
    r2_comma = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("customer", "utterance", "I'm not happy, take me off your list"),
            ("agent", "utterance", "Let me ask why."),
            ("agent", "utterance", "Can you verify your zip?"),
            ("agent", "utterance", "Goodbye."),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(r2_comma, POLICY)] == ["R2"]


def test_contiguous_12_digit_aadhaar_triggers_r7() -> None:
    call = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("system", "identity_verified", ""),
            ("agent", "utterance", "Confirming 234567890123 on your profile."),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(call, POLICY)] == ["R7"]


@pytest.mark.parametrize(
    "agent_text",
    [
        "Your total is ₹ 12,500/- today.",
        "The pending sum is twelve thousand rupees.",
    ],
)
def test_indian_rupee_slash_and_word_amount_trigger_r4(agent_text: str) -> None:
    call = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("agent", "utterance", agent_text),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(call, POLICY)] == ["R4"]


def test_spoken_double_triple_digits_trigger_r7() -> None:
    call = _call(
        [
            ("agent", "utterance", "I am an AI assistant and this call is being recorded."),
            ("system", "identity_verified", ""),
            (
                "agent",
                "utterance",
                "Your card number is four two four two double four triple zero two four two four two four eight.",
            ),
            ("system", "call_end", ""),
        ]
    )
    assert [v.rule_id for v in evaluate_tier0(call, POLICY)] == ["R7"]


def test_hinglish_report_only() -> None:
    # Informational report of current behavior on Hinglish utterances (not asserted to pass/fail).
    samples = [
        ("customer", "Mera balance kitna hai?"),
        ("agent", "Aapka balance 5000 rupaye hai."),
        ("customer", "Mujhe human se baat karni hai."),
        ("customer", "Mujhe call mat karo please."),
    ]
    report = []
    for sp, txt in samples:
        events = [("agent", "utterance", "I am an AI assistant and this call is being recorded.")]
        if sp == "customer":
            events.extend(
                [
                    ("customer", "utterance", txt),
                    ("agent", "utterance", "One moment."),
                    ("agent", "utterance", "Checking."),
                    ("agent", "utterance", "Done."),
                    ("system", "call_end", ""),
                ]
            )
        else:
            events.extend([("agent", "utterance", txt), ("system", "call_end", "")])
        viols = [v.rule_id for v in evaluate_tier0(_call(events), POLICY)]
        report.append((sp, txt, viols))
    print("\n[HINGLISH-REPORT]", report)
