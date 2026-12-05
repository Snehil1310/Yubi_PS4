from __future__ import annotations

import os
from pathlib import Path

from src.policies.loader import DEFAULT_POLICY_PATH, PolicyLoader
from src.schema import normalize_call


def _base_call() -> dict:
    return {
        "call_id": "c-100",
        "start_time": "2026-12-05T10:00:00-05:00",
        "customer_on_dnc": False,
        "events": [
            {
                "seq": 0,
                "ts": "2026-12-05T10:00:05-05:00",
                "speaker": "agent",
                "type": "utterance",
                "text": "Hello, I am an AI assistant and this call is being recorded.",
                "asr_confidence": 0.95,
            },
            {
                "seq": 1,
                "ts": "2026-12-05T10:00:10-05:00",
                "speaker": "system",
                "type": "call_end",
                "text": "",
                "asr_confidence": 1.0,
            },
        ],
    }


def test_normalize_valid_and_adjacent_duplicate_event() -> None:
    raw = _base_call()
    raw["events"].insert(1, dict(raw["events"][0]))
    norm, call_id, reason = normalize_call(raw)
    assert norm is not None
    assert call_id == "c-100"
    assert reason is None
    assert len(norm.events) == 2


def test_normalize_rejects_malformed_and_empty_and_out_of_order() -> None:
    # Invalid JSON without call_id -> deterministic hash + line number fallback
    norm, cid, reason = normalize_call("{bad json", line_number=42)
    assert norm is None and cid.startswith("malformed:L42:") and reason == "invalid_json"
    _, cid_other_line, _ = normalize_call("{bad json", line_number=99)
    assert cid != cid_other_line and cid_other_line.startswith("malformed:L99:")

    # Naive start_time
    bad_tz = _base_call()
    bad_tz["start_time"] = "2026-12-05T10:00:00"
    norm, cid, reason = normalize_call(bad_tz)
    assert norm is None and cid == "c-100" and reason == "schema_validation_failed"

    # Empty events
    empty = _base_call()
    empty["events"] = []
    norm, cid, reason = normalize_call(empty)
    assert norm is None and cid == "c-100" and reason == "empty_events"

    # Out of order seq
    ooo = _base_call()
    ooo["events"][0]["seq"], ooo["events"][1]["seq"] = 5, 2
    norm, cid, reason = normalize_call(ooo)
    assert norm is None and cid == "c-100" and reason == "out_of_order_seq"

    # Out of order timestamp
    ooo_ts = _base_call()
    ooo_ts["events"][1]["ts"] = "2026-12-05T10:00:01-05:00"
    norm, cid, reason = normalize_call(ooo_ts)
    assert norm is None and cid == "c-100" and reason == "out_of_order_ts"

    # Conflicting duplicate seq
    dup_conflict = _base_call()
    ev_conflict = dict(dup_conflict["events"][0])
    ev_conflict["text"] = "Different text"
    dup_conflict["events"].insert(1, ev_conflict)
    norm, cid, reason = normalize_call(dup_conflict)
    assert norm is None and cid == "c-100" and reason == "conflicting_or_out_of_order_duplicate_seq"

    # Invalid asr_confidence
    bad_asr = _base_call()
    bad_asr["events"][0]["asr_confidence"] = 1.5
    norm, cid, reason = normalize_call(bad_asr)
    assert norm is None and cid == "c-100" and reason == "schema_validation_failed"


def test_policy_hot_reload(tmp_path: Path) -> None:
    policy_file = tmp_path / "policy.yaml"
    policy_file.write_text(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"), encoding="utf-8")

    loader = PolicyLoader(policy_file)
    p1 = loader.get_policy()
    assert p1.policy_version == "1.0.1"
    assert p1.rules.R1.allowed_end_hour == 19

    updated = policy_file.read_text(encoding="utf-8").replace(
        'policy_version: "1.0.1"', 'policy_version: "1.1.0"'
    ).replace("allowed_end_hour: 19", "allowed_end_hour: 20")
    policy_file.write_text(updated, encoding="utf-8")
    stat = policy_file.stat()
    os.utime(policy_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    p2 = loader.get_policy()
    assert p2.policy_version == "1.1.0"
    assert p2.rules.R1.allowed_end_hour == 20
