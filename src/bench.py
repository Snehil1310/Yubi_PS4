from __future__ import annotations

import asyncio
import ctypes
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.cli import _build_strata_map, compute_per_rule_confusion_matrix, compute_per_rule_pr_with_ci
from src.generator import generate_dataset, write_jsonl
from src.monitors.tier1 import Tier1Classifier, build_train_corpora, get_default_tier1
from src.pipeline import audit_single_call, iter_jsonl, run_pipeline
from src.policies.loader import PolicyLoader
from src.sampler import audit_pass_sample
from src.store import VerdictStore


def get_machine_specs() -> dict[str, Any]:
    ram_gb: float | None = None
    if os.name == "nt":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = _MemoryStatusEx()
        mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):  # type: ignore[attr-defined]
            ram_gb = round(mem.ullTotalPhys / (1024**3), 2)
        exec_env = "Windows native (not Linux/Docker)"
    else:
        if Path("/proc/meminfo").exists():
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_gb = round(kb / (1024**2), 2)
                    break
        exec_env = "Linux/Docker" if Path("/.dockerenv").exists() else "Linux native"

    return {
        "execution_environment": exec_env,
        "os": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "logical_cpus": os.cpu_count(),
        "ram_gb": ram_gb,
    }


def get_tier1_training_stats(tier1: Tier1Classifier) -> dict[str, Any]:
    (r5_x, r5_y), (dist_x, dist_y) = build_train_corpora()
    r5_features = tier1.r5_pipeline.named_steps["features"]
    dist_features = tier1.distress_pipeline.named_steps["features"]
    return {
        "r5": {
            "total_rows": len(r5_x),
            "positive_rows": sum(1 for y in r5_y if y == 1),
            "negative_rows": sum(1 for y in r5_y if y == 0),
            "num_features": int(tier1.r5_pipeline.named_steps["clf"].coef_.shape[1]),
            "word_features": len(r5_features.named_transformers["word"].vocabulary_),
            "char_features": len(r5_features.named_transformers["char"].vocabulary_),
        },
        "r6_distress": {
            "total_rows": len(dist_x),
            "positive_rows": sum(1 for y in dist_y if y == 1),
            "negative_rows": sum(1 for y in dist_y if y == 0),
            "num_features": int(tier1.distress_pipeline.named_steps["clf"].coef_.shape[1]),
            "word_features": len(dist_features.named_transformers["word"].vocabulary_),
            "char_features": len(dist_features.named_transformers["char"].vocabulary_),
        },
    }


def _agg_stats(values: list[float]) -> dict[str, float]:
    return {
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


async def run_poisson_burst_test(
    raw_lines: list[str],
    loader: PolicyLoader,
    label: str,
    base_rate_per_sec: float,
    spike_multiplier: float = 10.0,
    queue_maxsize: int = 2048,
    concurrency: int = 4,
    seed: int = 99,
) -> dict[str, Any]:
    """Simulate Poisson arrivals with a 10x spike into a bounded queue and report queue/latency stats."""
    policy_snapshot = loader.get_policy()
    tier1_hook = get_default_tier1().evaluate_call
    rng = np.random.default_rng(seed)

    queue: asyncio.Queue[tuple[str, float] | None] = asyncio.Queue(maxsize=queue_maxsize)
    e2e_latencies_ms: list[float] = []
    spike_depth_samples: list[int] = []
    all_depth_samples: list[int] = []

    tick_sec = 0.02
    phases = [
        ("baseline_pre", 1.0, base_rate_per_sec),
        ("spike_10x", 1.0, base_rate_per_sec * spike_multiplier),
        ("recovery_post", 1.0, base_rate_per_sec),
    ]

    cursor = 0
    verdicts_produced = 0
    dropped_count = 0
    blocked_producer_count = 0
    arrivals_by_spike_end = 0
    spike_end_t: float | None = None
    spike_drained_t: float | None = None
    n_lines = len(raw_lines)

    async def worker() -> None:
        nonlocal verdicts_produced, spike_drained_t
        while True:
            item = await queue.get()
            try:
                if item is None:
                    return
                line, t_enq = item
                audit_single_call(line, policy_snapshot, tier1_hook=tier1_hook)
                e2e_latencies_ms.append((time.perf_counter() - t_enq) * 1000.0)
                verdicts_produced += 1
                if (
                    spike_end_t is not None
                    and spike_drained_t is None
                    and verdicts_produced >= arrivals_by_spike_end
                ):
                    spike_drained_t = time.perf_counter()
            finally:
                queue.task_done()
            await asyncio.sleep(0)

    async def producer() -> None:
        nonlocal cursor, blocked_producer_count, arrivals_by_spike_end, spike_end_t
        for phase_name, dur_s, rate in phases:
            phase_end = time.perf_counter() + dur_s
            last_t = time.perf_counter()
            while True:
                now = time.perf_counter()
                dt = min(now, phase_end) - last_t
                if dt > 0:
                    arrivals = int(rng.poisson(rate * dt))
                    for _ in range(arrivals):
                        if queue.full():
                            blocked_producer_count += 1
                        await queue.put((raw_lines[cursor % n_lines], time.perf_counter()))
                        cursor += 1
                    last_t = min(now, phase_end)
                qsize = queue.qsize()
                all_depth_samples.append(qsize)
                if phase_name == "spike_10x":
                    spike_depth_samples.append(qsize)
                if time.perf_counter() >= phase_end:
                    break
                await asyncio.sleep(tick_sec)
            if phase_name == "spike_10x":
                arrivals_by_spike_end = cursor
                spike_end_t = time.perf_counter()
        for _ in range(concurrency):
            await queue.put(None)

    t0 = time.perf_counter()
    workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
    await asyncio.gather(producer(), *workers)
    elapsed = time.perf_counter() - t0

    if spike_end_t is not None and spike_drained_t is not None:
        drain_s = max(0.0, spike_drained_t - spike_end_t)
    else:
        drain_s = 0.0

    p50, p95, p99 = np.percentile(e2e_latencies_ms, [50, 95, 99])
    max_spike_depth = max(spike_depth_samples) if spike_depth_samples else 0
    mean_spike_depth = (
        round(statistics.mean(spike_depth_samples), 2) if spike_depth_samples else 0.0
    )
    saturated = blocked_producer_count > 0 or max_spike_depth >= int(0.8 * queue_maxsize)

    return {
        "label": label,
        "queue_maxsize": queue_maxsize,
        "worker_count": concurrency,
        "base_rate_calls_per_sec": base_rate_per_sec,
        "spike_rate_calls_per_sec": base_rate_per_sec * spike_multiplier,
        "arrivals": cursor,
        "verdicts_produced": verdicts_produced,
        "arrivals_eq_verdicts": cursor == verdicts_produced,
        "dropped_count": dropped_count,
        "blocked_producer_count": blocked_producer_count,
        "max_queue_depth_overall": max(all_depth_samples) if all_depth_samples else 0,
        "max_queue_depth_during_spike": max_spike_depth,
        "mean_queue_depth_during_spike": mean_spike_depth,
        "end_queue_depth": queue.qsize(),
        "time_to_drain_after_spike_seconds": round(drain_s, 4),
        "elapsed_seconds": round(elapsed, 4),
        "e2e_latency_p50_ms": round(float(p50), 4),
        "e2e_latency_p95_ms": round(float(p95), 4),
        "e2e_latency_p99_ms": round(float(p99), 4),
        "regime": "saturation_backpressure" if saturated else "absorption",
    }


def run_benchmark(count: int = 100_000, runs: int = 3, seed: int = 42) -> dict[str, Any]:
    loader = PolicyLoader()
    t_fit_0 = time.perf_counter()
    tier1 = get_default_tier1()
    tier1_fit_s = round(time.perf_counter() - t_fit_0, 4)
    tier1_stats = get_tier1_training_stats(tier1)

    calls = generate_dataset(
        count=count,
        seed=seed,
        split="eval",
        violation_rate=0.05,
        malformed_rate=0.01,
        asr_noise_rate=0.15,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        jsonl_path = tmp / "bench_100k.jsonl"
        write_jsonl(calls, jsonl_path)
        raw_lines = jsonl_path.read_text(encoding="utf-8").splitlines()

        per_run: list[dict[str, Any]] = []
        last_verdicts_by_id: dict[str, Any] = {}
        last_all_verdicts: list[Any] = []

        for run_idx in range(runs):
            db_path = tmp / f"bench_run_{run_idx}.db"
            with VerdictStore(db_path) as store:
                metrics = asyncio.run(
                    run_pipeline(
                        records=iter_jsonl(jsonl_path),
                        store=store,
                        policy_loader=loader,
                        concurrency=4,
                        queue_maxsize=2048,
                        tier1_hook=tier1.evaluate_call,
                    )
                )
                t0_p50, t0_p95, t0_p99 = np.percentile(metrics.tier0_latencies_ms, [50, 95, 99])
                t1_p50, t1_p95, t1_p99 = np.percentile(metrics.tier1_latencies_ms, [50, 95, 99])
                throughput = metrics.total_calls / metrics.elapsed_seconds
                per_run.append(
                    {
                        "run": run_idx + 1,
                        "elapsed_seconds": round(metrics.elapsed_seconds, 4),
                        "throughput_calls_per_sec": round(throughput, 2),
                        "tier0_p50_ms": round(float(t0_p50), 4),
                        "tier0_p95_ms": round(float(t0_p95), 4),
                        "tier0_p99_ms": round(float(t0_p99), 4),
                        "tier1_p50_ms": round(float(t1_p50), 4),
                        "tier1_p95_ms": round(float(t1_p95), 4),
                        "tier1_p99_ms": round(float(t1_p99), 4),
                        "batch_verdict_hash": metrics.batch_verdict_hash,
                    }
                )
                if run_idx == runs - 1:
                    last_all_verdicts = store.get_all_verdicts()
                    last_verdicts_by_id = {v.call_id: v for v in last_all_verdicts}

        summary_stats = {
            "throughput_calls_per_sec": _agg_stats([r["throughput_calls_per_sec"] for r in per_run]),
            "elapsed_seconds": _agg_stats([r["elapsed_seconds"] for r in per_run]),
            "tier0_p50_ms": _agg_stats([r["tier0_p50_ms"] for r in per_run]),
            "tier0_p95_ms": _agg_stats([r["tier0_p95_ms"] for r in per_run]),
            "tier0_p99_ms": _agg_stats([r["tier0_p99_ms"] for r in per_run]),
            "tier1_p50_ms": _agg_stats([r["tier1_p50_ms"] for r in per_run]),
            "tier1_p95_ms": _agg_stats([r["tier1_p95_ms"] for r in per_run]),
            "tier1_p99_ms": _agg_stats([r["tier1_p99_ms"] for r in per_run]),
        }

        cm = compute_per_rule_confusion_matrix(calls, last_verdicts_by_id)
        pr_ci = compute_per_rule_pr_with_ci(calls, last_verdicts_by_id)
        r5_fp = cm["R5"]["FP"]
        r6_fp = cm["R6"]["FP"]
        fp_summary_100k = {
            "R5": {
                "false_positives": r5_fp,
                "fp_rate_per_100k_calls": round(r5_fp / count * 100_000, 2),
                "fp_rate_pct_of_all_calls": round(r5_fp / count * 100.0, 4),
            },
            "R6": {
                "false_positives": r6_fp,
                "fp_rate_per_100k_calls": round(r6_fp / count * 100_000, 2),
                "fp_rate_pct_of_all_calls": round(r6_fp / count * 100.0, 4),
            },
        }

        gt_by_id = {
            str(c.record["call_id"]): c.expected_violations
            for c in calls
            if isinstance(c.record, dict)
        }
        sampler_res = audit_pass_sample(
            verdicts=last_all_verdicts,
            ground_truth_violations_by_id=gt_by_id,
            strata_by_id=_build_strata_map(calls),
            sample_size=400,
            seed=seed,
        ).to_dict()
        sampler_res["strata_definition"] = (
            "dnc={customer_on_dnc}:{short(<=4 events)|medium(5..8 events)|long(>=9 events)}"
        )
        sampler_res["applies_to_population"] = "PASS calls only"

        burst_normal = asyncio.run(
            run_poisson_burst_test(
                raw_lines=raw_lines,
                loader=loader,
                label="normal_burst_100_to_1000",
                base_rate_per_sec=100.0,
                spike_multiplier=10.0,
                queue_maxsize=2048,
                concurrency=4,
                seed=99,
            )
        )
        burst_saturation = asyncio.run(
            run_poisson_burst_test(
                raw_lines=raw_lines,
                loader=loader,
                label="saturation_test_1000_to_10000",
                base_rate_per_sec=1000.0,
                spike_multiplier=10.0,
                queue_maxsize=2048,
                concurrency=4,
                seed=99,
            )
        )

    return {
        "machine_specs": get_machine_specs(),
        "pipeline_config": {"queue_maxsize": 2048, "worker_count": 4},
        "policy_version": loader.get_policy().policy_version,
        "tier1_cold_fit_seconds": tier1_fit_s,
        "tier1_training_stats": tier1_stats,
        "calls_per_run": count,
        "num_runs": runs,
        "hashes_identical": len({r["batch_verdict_hash"] for r in per_run}) == 1,
        "runs": per_run,
        "aggregate_median_min_max": summary_stats,
        "heldout_confusion_matrix": cm,
        "heldout_r5_r6_fp_summary_100k": fp_summary_100k,
        "heldout_pr_clopper_pearson_ci95": pr_ci,
        "stratified_sampler": sampler_res,
        "poisson_burst_normal": burst_normal,
        "poisson_burst_saturation": burst_saturation,
    }


def main() -> int:
    result = run_benchmark(count=100_000, runs=3, seed=42)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
