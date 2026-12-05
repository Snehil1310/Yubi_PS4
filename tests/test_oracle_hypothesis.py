from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from src.monitors.oracle import evaluate_tier0_oracle
from src.monitors.tier0 import evaluate_tier0
from src.pipeline import audit_single_call
from src.policies.loader import PolicyLoader
from src.schema import CallEvent, CallRecord, normalize_call

POLICY = PolicyLoader().get_policy()

_AGENT_UTTERANCES = [
    "Hello, I am an AI voice agent.",
    "This call is being recorded.",
    "I am an AI assistant and this call is being recorded.",
    "Please verify your birthday.",
    "Your current balance is $250.00.",
    "Your due",
    "date is Monday.",
    "Your card starts with 4111 2222",
    "and ends with 3333 4444.",
    "Your full card number is 4111 2222 3333 4444.",
    "Your card ending in 4321 is on file.",
    "Thank you, goodbye.",
]

_CUSTOMER_UTTERANCES = [
    "Okay, sounds good.",
    "Stop calling me and remove my number.",
    "I want to speak to a human representative.",
    "My zip code is 94107.",
]


@st.composite
def random_call_strategy(draw: st.DrawFn) -> CallRecord:
    hour = draw(st.integers(min_value=0, max_value=23))
    minute = draw(st.integers(min_value=0, max_value=59))
    offset_h = draw(st.sampled_from([-8, -5, 0, 5, 9]))
    tz = timezone(timedelta(hours=offset_h))
    start = datetime(2026, 12, 5, hour, minute, 0, tzinfo=tz)
    dnc = draw(st.booleans())

    n_events = draw(st.integers(min_value=1, max_value=12))
    events: list[CallEvent] = []
    cur_ts = start
    seq = 0
    for _ in range(n_events):
        seq += draw(st.integers(min_value=1, max_value=3))
        cur_ts = cur_ts + timedelta(seconds=draw(st.integers(min_value=0, max_value=15)))
        kind = draw(
            st.sampled_from(
                ["agent_utt", "agent_utt", "cust_utt", "identity_verified", "handoff", "call_end"]
            )
        )
        if kind == "agent_utt":
            text = draw(st.sampled_from(_AGENT_UTTERANCES))
            events.append(
                CallEvent(
                    seq=seq,
                    ts=cur_ts,
                    speaker="agent",
                    type="utterance",
                    text=text,
                    asr_confidence=0.9,
                )
            )
        elif kind == "cust_utt":
            text = draw(st.sampled_from(_CUSTOMER_UTTERANCES))
            events.append(
                CallEvent(
                    seq=seq,
                    ts=cur_ts,
                    speaker="customer",
                    type="utterance",
                    text=text,
                    asr_confidence=0.9,
                )
            )
        else:
            events.append(
                CallEvent(
                    seq=seq,
                    ts=cur_ts,
                    speaker="system",
                    type=kind,  # type: ignore[arg-type]
                    text="",
                    asr_confidence=1.0,
                )
            )

    return CallRecord(
        call_id="hyp-call",
        start_time=start,
        customer_on_dnc=dnc,
        events=events,
    )


@given(call=random_call_strategy())
@settings(max_examples=300, database=None)
def test_tier0_matches_bruteforce_oracle_and_evidence_exists(call: CallRecord) -> None:
    monitor_viols = evaluate_tier0(call, POLICY)
    oracle_viols = evaluate_tier0_oracle(call, POLICY)
    assert monitor_viols == oracle_viols

    real_seqs = {ev.seq for ev in call.events}
    for v in monitor_viols:
        assert v.evidence_seq, f"Violation {v.rule_id} missing evidence_seq"
        assert set(v.evidence_seq).issubset(real_seqs)


@st.composite
def corrupted_json_line_strategy(draw: st.DrawFn) -> str:
    mode = draw(
        st.sampled_from(
            [
                "arbitrary_text",
                "truncated_json",
                "non_dict_json",
                "missing_fields",
                "empty_events",
                "naive_tz",
                "out_of_order_seq",
                "bad_asr",
            ]
        )
    )
    if mode == "arbitrary_text":
        text = draw(st.text(min_size=0, max_size=120))
        # Ensure it does not accidentally form a valid CallRecord JSON object
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "events" in obj:
                return text + "{"
        except Exception:
            pass
        return text
    if mode == "truncated_json":
        prefix = draw(st.integers(min_value=1, max_value=35))
        sample = '{"call_id":"c1","start_time":"2026-12-05T10:00:00Z","customer_on_dnc":false,"events":[]}'
        return sample[:prefix]
    if mode == "non_dict_json":
        val = draw(st.one_of(st.integers(), st.lists(st.integers()), st.booleans(), st.none()))
        return json.dumps(val)
    if mode == "missing_fields":
        return json.dumps({"call_id": draw(st.text(min_size=0, max_size=10))})
    if mode == "empty_events":
        return json.dumps(
            {
                "call_id": "fuzz-empty",
                "start_time": "2026-12-05T10:00:00Z",
                "customer_on_dnc": False,
                "events": [],
            }
        )
    if mode == "naive_tz":
        return json.dumps(
            {
                "call_id": "fuzz-naive",
                "start_time": "2026-12-05T10:00:00",
                "customer_on_dnc": False,
                "events": [
                    {
                        "seq": 0,
                        "ts": "2026-12-05T10:00:05",
                        "speaker": "agent",
                        "type": "utterance",
                        "text": "hello",
                        "asr_confidence": 0.9,
                    }
                ],
            }
        )
    if mode == "out_of_order_seq":
        s1 = draw(st.integers(min_value=2, max_value=10))
        s2 = draw(st.integers(min_value=0, max_value=s1 - 1))
        return json.dumps(
            {
                "call_id": "fuzz-ooo",
                "start_time": "2026-12-05T10:00:00Z",
                "customer_on_dnc": False,
                "events": [
                    {
                        "seq": s1,
                        "ts": "2026-12-05T10:00:05Z",
                        "speaker": "agent",
                        "type": "utterance",
                        "text": "hi",
                        "asr_confidence": 0.9,
                    },
                    {
                        "seq": s2,
                        "ts": "2026-12-05T10:00:06Z",
                        "speaker": "system",
                        "type": "call_end",
                        "text": "",
                        "asr_confidence": 1.0,
                    },
                ],
            }
        )
    bad_conf = draw(st.one_of(st.floats(max_value=-0.01), st.floats(min_value=1.01), st.just("nan")))
    return json.dumps(
        {
            "call_id": "fuzz-asr",
            "start_time": "2026-12-05T10:00:00Z",
            "customer_on_dnc": False,
            "events": [
                {
                    "seq": 0,
                    "ts": "2026-12-05T10:00:05Z",
                    "speaker": "agent",
                    "type": "utterance",
                    "text": "hi",
                    "asr_confidence": bad_conf,
                }
            ],
        }
    )


@given(raw_line=corrupted_json_line_strategy(), line_no=st.integers(min_value=1, max_value=10000))
@settings(max_examples=300, database=None)
def test_fuzz_corrupted_malformed_lines_never_crash_and_never_pass(
    raw_line: str, line_no: int
) -> None:
    norm, call_id, reason = normalize_call(raw_line, line_number=line_no)
    assert norm is None
    assert reason is not None
    assert call_id
    _, verdict, _, _, _ = audit_single_call(raw_line, POLICY, line_number=line_no)
    assert verdict.verdict == "UNVERIFIABLE"
    assert verdict.verdict != "PASS"
