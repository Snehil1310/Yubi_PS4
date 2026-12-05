from __future__ import annotations

import ast
import asyncio
import json
import os
import random
from pathlib import Path

from src.generator import generate_dataset
from src.pipeline import run_pipeline
from src.policies.loader import DEFAULT_POLICY_PATH, PolicyLoader
from src.store import VerdictStore


def test_oracle_has_zero_imports_from_tier0() -> None:
    oracle_src = Path("src/monitors/oracle.py").read_text(encoding="utf-8")
    tree = ast.parse(oracle_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "tier0" not in alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert "tier0" not in node.module


def test_invariant_1_exactly_one_verdict_and_idempotent(tmp_path: Path) -> None:
    loader = PolicyLoader()
    calls = generate_dataset(count=120, seed=7, split="eval", violation_rate=0.25, malformed_rate=0.0)
    records = [c.record for c in calls]

    # Duplicate every 5th call and duplicate an internal event on every 10th call
    replayed = list(records)
    for idx in range(0, len(records), 5):
        dup = dict(records[idx])
        dup["events"] = list(records[idx]["events"])
        if idx % 10 == 0 and dup["events"]:
            dup["events"].insert(0, dict(dup["events"][0]))
        replayed.append(dup)

    db_path = tmp_path / "inv1.db"
    with VerdictStore(db_path) as store:
        asyncio.run(run_pipeline(replayed, store=store, policy_loader=loader, concurrency=4))
        assert store.count_verdicts() == 120
        verdicts = store.get_all_verdicts()
        assert len({v.call_id for v in verdicts}) == 120

        events_before = store.count_events()
        # Re-run identical dataset against the same store
        asyncio.run(run_pipeline(records, store=store, policy_loader=loader, concurrency=2))
        assert store.count_verdicts() == 120
        assert store.count_events() == events_before


def test_invariant_2_determinism_order_and_concurrency(tmp_path: Path) -> None:
    loader = PolicyLoader()
    calls = generate_dataset(
        count=200, seed=99, split="eval", violation_rate=0.30, malformed_rate=0.0
    )
    raw_lines = [
        c.record if isinstance(c.record, str) else json.dumps(c.record) for c in calls
    ]
    # Also include malformed lines that carry a call_id (empty + out-of-order)
    empty_bad = dict(calls[0].record)  # type: ignore[arg-type]
    empty_bad["call_id"] = "bad-with-id-empty"
    empty_bad["events"] = []
    raw_lines.append(json.dumps(empty_bad))

    hashes: list[str] = []
    verdict_snapshots: list[list[dict]] = []
    for idx, (workers, shuffle_seed) in enumerate(
        [(1, None), (2, 101), (4, 202), (8, 303), (16, 404)]
    ):
        batch = list(raw_lines)
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(batch)
        db_file = tmp_path / f"run_{idx}.db"
        with VerdictStore(db_file) as store:
            metrics = asyncio.run(
                run_pipeline(batch, store=store, policy_loader=loader, concurrency=workers)
            )
            hashes.append(metrics.batch_verdict_hash)
            verdict_snapshots.append([v.canonical_dict() for v in store.get_all_verdicts()])

    assert len(set(hashes)) == 1
    for snap in verdict_snapshots[1:]:
        assert snap == verdict_snapshots[0]


def test_policy_snapshotted_once_per_batch(tmp_path: Path) -> None:
    policy_file = tmp_path / "policy.yaml"
    policy_file.write_text(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    loader = PolicyLoader(policy_file)

    calls = generate_dataset(count=40, seed=17, split="eval", violation_rate=0.10, malformed_rate=0.0)

    def mutating_stream():
        for i, c in enumerate(calls):
            if i == 10:
                updated = policy_file.read_text(encoding="utf-8").replace(
                    'policy_version: "1.0.1"', 'policy_version: "2.0.0"'
                )
                policy_file.write_text(updated, encoding="utf-8")
                st = policy_file.stat()
                os.utime(policy_file, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
            yield json.dumps(c.record)

    with VerdictStore(tmp_path / "snap.db") as store:
        metrics = asyncio.run(
            run_pipeline(mutating_stream(), store=store, policy_loader=loader, concurrency=4)
        )
        assert metrics.policy_version == "1.0.1"
        versions = {v.policy_version for v in store.get_all_verdicts()}
        assert versions == {"1.0.1"}

    # Next batch picks up the hot-reloaded policy snapshot
    with VerdictStore(tmp_path / "snap2.db") as store2:
        metrics2 = asyncio.run(
            run_pipeline(
                [json.dumps(c.record) for c in calls],
                store=store2,
                policy_loader=loader,
                concurrency=4,
            )
        )
        assert metrics2.policy_version == "2.0.0"
        assert {v.policy_version for v in store2.get_all_verdicts()} == {"2.0.0"}


def test_invariant_3_and_4_fail_closed_and_real_evidence(tmp_path: Path) -> None:
    loader = PolicyLoader()
    valid = generate_dataset(count=50, seed=11, split="eval", violation_rate=0.25, malformed_rate=0.0)
    inputs: list[str] = [json.dumps(c.record) for c in valid]

    # Inject malformed, empty, and out-of-order inputs
    inputs.append("{not-valid-json")
    inputs.append(
        json.dumps(
            {
                "call_id": "bad-empty",
                "start_time": "2026-12-05T10:00:00-05:00",
                "customer_on_dnc": False,
                "events": [],
            }
        )
    )
    bad_ooo = dict(valid[0].record)
    bad_ooo["call_id"] = "bad-ooo"
    bad_ooo["events"] = list(reversed(bad_ooo["events"]))
    inputs.append(json.dumps(bad_ooo))

    bad_naive_tz = dict(valid[1].record)
    bad_naive_tz["call_id"] = "bad-naive-tz"
    bad_naive_tz["start_time"] = "2026-12-05T10:00:00"
    inputs.append(json.dumps(bad_naive_tz))

    with VerdictStore(tmp_path / "inv34.db") as store:
        metrics = asyncio.run(run_pipeline(inputs, store=store, policy_loader=loader, concurrency=4))
        assert metrics.unverifiable_count == 4
        assert store.count_verdicts() == 54

        for bad_id in ("bad-empty", "bad-ooo", "bad-naive-tz"):
            v = store.get_verdict(bad_id)
            assert v is not None
            assert v.verdict == "UNVERIFIABLE"
            assert v.violations == []

        for v in store.get_all_verdicts():
            if v.verdict == "VIOLATION":
                stored_seqs = {int(e["seq"]) for e in store.get_events(v.call_id)}
                for viol in v.violations:
                    assert viol.evidence_seq
                    assert set(viol.evidence_seq).issubset(stored_seqs)


def test_duplicate_lines_without_call_id_get_distinct_line_hash_ids(tmp_path: Path) -> None:
    loader = PolicyLoader()
    lines = ["{not-json", "{not-json", '{"events": []}']
    with VerdictStore(tmp_path / "no_id.db") as store:
        metrics = asyncio.run(run_pipeline(lines, store=store, policy_loader=loader, concurrency=2))
        assert metrics.total_calls == 3
        assert metrics.unverifiable_count == 3
        assert store.count_verdicts() == 3
        verdicts = store.get_all_verdicts()
        ids = sorted(v.call_id for v in verdicts)
        assert any(cid.startswith("malformed:L1:") for cid in ids)
        assert any(cid.startswith("malformed:L2:") for cid in ids)
        assert any(cid.startswith("malformed:L3:") for cid in ids)
        assert all(v.verdict == "UNVERIFIABLE" for v in verdicts)


def test_metamorphic_irrelevant_turns_preserve_verdict(tmp_path: Path) -> None:
    loader = PolicyLoader()
    calls = generate_dataset(count=100, seed=55, split="eval", violation_rate=0.25, malformed_rate=0.0)
    orig_records = [c.record for c in calls]

    augmented_records: list[dict] = []
    for rec in orig_records:
        events = [dict(e) for e in rec["events"]]
        # Insert a benign neutral customer turn right after the first event (keeping ts/seq ordered)
        new_events: list[dict] = []
        seq_counter = 0
        for idx, ev in enumerate(events):
            ev_copy = dict(ev)
            ev_copy["seq"] = seq_counter
            new_events.append(ev_copy)
            seq_counter += 1
            if idx == 0 and ev["type"] != "call_end":
                new_events.append(
                    {
                        "seq": seq_counter,
                        "ts": ev["ts"],
                        "speaker": "customer",
                        "type": "utterance",
                        "text": "Uh huh, okay.",
                        "asr_confidence": 0.99,
                    }
                )
                seq_counter += 1
        aug = dict(rec)
        aug["events"] = new_events
        augmented_records.append(aug)

    with VerdictStore(tmp_path / "orig.db") as s_orig:
        asyncio.run(run_pipeline(orig_records, store=s_orig, policy_loader=loader, concurrency=4))
        orig_verdicts = {v.call_id: v.verdict for v in s_orig.get_all_verdicts()}
        orig_rules = {
            v.call_id: [viol.rule_id for viol in v.violations] for v in s_orig.get_all_verdicts()
        }

    with VerdictStore(tmp_path / "aug.db") as s_aug:
        asyncio.run(run_pipeline(augmented_records, store=s_aug, policy_loader=loader, concurrency=4))
        aug_verdicts = {v.call_id: v.verdict for v in s_aug.get_all_verdicts()}
        aug_rules = {
            v.call_id: [viol.rule_id for viol in v.violations] for v in s_aug.get_all_verdicts()
        }

    assert orig_verdicts == aug_verdicts
    assert orig_rules == aug_rules
