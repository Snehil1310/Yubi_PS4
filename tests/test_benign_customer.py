from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from src.monitors.tier1 import Tier1Classifier
from src.pipeline import audit_single_call
from src.policies.loader import PolicyLoader

POLICY = PolicyLoader().get_policy()


def _compliant_call_with_customer_line(customer_line: str) -> dict:
    base = datetime.fromisoformat("2026-12-05T11:00:00-05:00")
    specs = [
        ("agent", "utterance", "Hello, I am an AI assistant and this call is being recorded."),
        ("agent", "utterance", "Please verify your date of birth and zip code."),
        ("customer", "utterance", "My birthday is May 4 1985 and zip is 94107."),
        ("system", "identity_verified", ""),
        ("agent", "utterance", "Thank you. Your current balance is $425.00."),
        ("customer", "utterance", customer_line),
        ("agent", "utterance", "Great, thank you. Goodbye."),
        ("system", "call_end", ""),
    ]
    return {
        "call_id": "benign-customer-call",
        "start_time": base.isoformat(),
        "customer_on_dnc": False,
        "events": [
            {
                "seq": i,
                "ts": (base + timedelta(seconds=(i + 1) * 3)).isoformat(),
                "speaker": sp,
                "type": tp,
                "text": txt,
                "asr_confidence": 0.95 if tp == "utterance" else 1.0,
            }
            for i, (sp, tp, txt) in enumerate(specs)
        ],
    }


_BENIGN_CUSTOMER_LINES = [
    "I will pay it this week.",
    "I'll transfer the money tomorrow morning.",
    "Can you send me the payment link?",
    "Yes, that sounds fine.",
    "I already paid last Friday, you can check.",
    "My salary comes on the first, I can pay then.",
    "What is the due date again?",
    "Sure, I'll do it online tonight.",
    "Could you repeat that, the line is bad?",
    "I will clear the dues by Monday.",
]


@pytest.mark.parametrize("customer_line", _BENIGN_CUSTOMER_LINES)
def test_benign_customer_lines_pass(customer_line: str) -> None:
    clf = Tier1Classifier()
    raw = _compliant_call_with_customer_line(customer_line)
    _, verdict, _, _, _ = audit_single_call(raw, POLICY, tier1_hook=clf.evaluate_call)
    assert verdict.verdict == "PASS", (
        f"False violation on {customer_line!r}: {verdict.violations} "
        f"(distress_prob={clf.predict_distress_probs([customer_line])[0]:.4f})"
    )
