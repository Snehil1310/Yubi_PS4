from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from src.monitors.tier0 import evaluate_tier0
from src.monitors.tier1 import get_default_tier1
from src.monitors.tier2 import LLMJudge
from src.policies.loader import CompiledPolicy, PolicyLoader
from src.schema import CallRecord, VerdictRecord, Violation, normalize_call
from src.store import VerdictStore

Tier1Hook = Callable[[CallRecord, CompiledPolicy], tuple[list[Violation], set[int]]]


@dataclass(frozen=True)
class PipelineMetrics:
    total_calls: int
    pass_count: int
    violation_count: int
    unverifiable_count: int
    elapsed_seconds: float
    batch_verdict_hash: str
    policy_version: str
    tier0_latencies_ms: list[float]
    tier1_latencies_ms: list[float]


def audit_single_call(
    raw: str | dict[str, Any],
    policy: CompiledPolicy,
    tier1_hook: Tier1Hook | None = None,
    line_number: int | None = None,
    tier2_judge: LLMJudge | None = None,
) -> tuple[CallRecord | None, VerdictRecord, str | None, float, float]:
    """Normalize and evaluate a single raw call input."""
    call, call_id, reason = normalize_call(raw, line_number=line_number)
    if call is None:
        verdict = VerdictRecord(
            call_id=call_id,
            verdict="UNVERIFIABLE",
            violations=[],
            policy_version=policy.policy_version,
        )
        return None, verdict, reason, 0.0, 0.0

    t1_ms = 0.0
    t1_violations: list[Violation] = []
    extra_r6_seqs: set[int] | None = None
    if tier1_hook is not None:
        t1_start = time.perf_counter()
        t1_violations, extra_r6_seqs = tier1_hook(call, policy)
        t1_ms = (time.perf_counter() - t1_start) * 1000.0

    t0_start = time.perf_counter()
    t0_violations = evaluate_tier0(call, policy, extra_r6_trigger_seqs=extra_r6_seqs)
    t0_ms = (time.perf_counter() - t0_start) * 1000.0

    t2_violations = tier2_judge.judge_call(call, policy) if tier2_judge is not None else []

    by_rule: dict[str, set[int]] = {}
    for viol in t0_violations + t1_violations + t2_violations:
        by_rule.setdefault(viol.rule_id, set()).update(viol.evidence_seq)

    merged = [
        Violation(rule_id=rid, evidence_seq=sorted(seqs))
        for rid, seqs in sorted(by_rule.items())
    ]
    verdict_status = "VIOLATION" if merged else "PASS"
    verdict = VerdictRecord(
        call_id=call.call_id,
        verdict=verdict_status,
        violations=merged,
        policy_version=policy.policy_version,
    )
    return call, verdict, None, t0_ms, t1_ms


async def run_pipeline(
    records: Iterable[str | dict[str, Any]],
    store: VerdictStore,
    policy_loader: PolicyLoader,
    concurrency: int = 4,
    queue_maxsize: int = 2048,
    db_batch_size: int = 500,
    tier1_hook: Tier1Hook | None = None,
    enable_tier1: bool = True,
    tier2_judge: LLMJudge | None = None,
) -> PipelineMetrics:
    """Async queue -> normalize -> Tier 0 -> Tier 1 -> batched SQLite verdict store."""
    start_t = time.perf_counter()
    # Snapshot policy once per batch so concurrent workers and mid-batch reloads never split versions.
    policy_snapshot = policy_loader.get_policy()
    active_tier1: Tier1Hook | None = (
        tier1_hook
        if tier1_hook is not None
        else (get_default_tier1().evaluate_call if enable_tier1 else None)
    )

    in_queue: asyncio.Queue[tuple[int, str | dict[str, Any]] | None] = asyncio.Queue(
        maxsize=queue_maxsize
    )
    out_queue: asyncio.Queue[tuple[CallRecord | None, VerdictRecord, str | None, float, float] | None] = asyncio.Queue(
        maxsize=queue_maxsize
    )

    total_calls = 0
    pass_count = 0
    violation_count = 0
    unverifiable_count = 0
    t0_latencies: list[float] = []
    t1_latencies: list[float] = []

    async def producer() -> None:
        for line_no, item in enumerate(records, start=1):
            await in_queue.put((line_no, item))
        for _ in range(concurrency):
            await in_queue.put(None)

    async def worker() -> None:
        while True:
            queued = await in_queue.get()
            try:
                if queued is None:
                    return
                line_no, raw = queued
                res = audit_single_call(
                    raw,
                    policy_snapshot,
                    tier1_hook=active_tier1,
                    line_number=line_no,
                    tier2_judge=tier2_judge,
                )
                await out_queue.put(res)
            finally:
                in_queue.task_done()

    async def writer() -> None:
        nonlocal total_calls, pass_count, violation_count, unverifiable_count
        batch: list[tuple[CallRecord | None, VerdictRecord, str | None]] = []
        done_workers = 0
        while True:
            item = await out_queue.get()
            try:
                if item is None:
                    done_workers += 1
                    if done_workers == concurrency:
                        if batch:
                            store.write_batch(batch)
                            batch.clear()
                        return
                    continue
                call, verdict, reason, t0_ms, t1_ms = item
                total_calls += 1
                if verdict.verdict == "PASS":
                    pass_count += 1
                elif verdict.verdict == "VIOLATION":
                    violation_count += 1
                else:
                    unverifiable_count += 1
                t0_latencies.append(t0_ms)
                t1_latencies.append(t1_ms)
                batch.append((call, verdict, reason))
                if len(batch) >= db_batch_size:
                    store.write_batch(batch)
                    batch.clear()
            finally:
                out_queue.task_done()

    async def run_workers_and_signal() -> None:
        worker_tasks = [asyncio.create_task(worker()) for _ in range(concurrency)]
        await asyncio.gather(*worker_tasks)
        for _ in range(concurrency):
            await out_queue.put(None)

    await asyncio.gather(producer(), run_workers_and_signal(), writer())
    elapsed = time.perf_counter() - start_t

    return PipelineMetrics(
        total_calls=total_calls,
        pass_count=pass_count,
        violation_count=violation_count,
        unverifiable_count=unverifiable_count,
        elapsed_seconds=elapsed,
        batch_verdict_hash=store.batch_verdict_hash(),
        policy_version=policy_snapshot.policy_version,
        tier0_latencies_ms=t0_latencies,
        tier1_latencies_ms=t1_latencies,
    )


def iter_jsonl(path: Path | str) -> Iterable[str]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                yield stripped
