from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from collections import Counter
from pathlib import Path

from src.generator import GeneratedCall, generate_dataset, write_jsonl
from src.pipeline import iter_jsonl, run_pipeline
from src.policies.loader import DEFAULT_POLICY_PATH, PolicyLoader
from src.report import ALL_RULES, write_report_html
from src.sampler import audit_pass_sample, bootstrap_precision_recall_ci
from src.schema import VerdictRecord
from src.store import VerdictStore


def compute_per_rule_confusion_matrix(
    generated_calls: list[GeneratedCall],
    verdicts_by_id: dict[str, VerdictRecord],
    rules: tuple[str, ...] = ALL_RULES,
) -> dict[str, dict[str, int]]:
    """Compute per-call TP/FP/FN/TN per rule over verifiable calls."""
    matrix = {r: {"TP": 0, "FP": 0, "FN": 0, "TN": 0} for r in rules}
    for gen in generated_calls:
        if gen.expected_verdict == "UNVERIFIABLE" or not isinstance(gen.record, dict):
            continue
        call_id = str(gen.record["call_id"])
        verdict = verdicts_by_id.get(call_id)
        if verdict is None or verdict.verdict == "UNVERIFIABLE":
            continue
        expected_set = set(gen.expected_violations)
        predicted_set = {v.rule_id for v in verdict.violations}
        for r in rules:
            exp = r in expected_set
            pred = r in predicted_set
            if exp and pred:
                matrix[r]["TP"] += 1
            elif (not exp) and pred:
                matrix[r]["FP"] += 1
            elif exp and (not pred):
                matrix[r]["FN"] += 1
            else:
                matrix[r]["TN"] += 1
    return matrix


def compute_per_rule_pr_with_ci(
    generated_calls: list[GeneratedCall],
    verdicts_by_id: dict[str, VerdictRecord],
    rules: tuple[str, ...] = ALL_RULES,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, object]]:
    """Compute precision/recall with 95% bootstrap CI per rule on verifiable held-out calls."""
    y_true_by_rule: dict[str, list[int]] = {r: [] for r in rules}
    y_pred_by_rule: dict[str, list[int]] = {r: [] for r in rules}

    for gen in generated_calls:
        if gen.expected_verdict == "UNVERIFIABLE" or not isinstance(gen.record, dict):
            continue
        call_id = str(gen.record["call_id"])
        verdict = verdicts_by_id.get(call_id)
        if verdict is None or verdict.verdict == "UNVERIFIABLE":
            continue
        exp_set = set(gen.expected_violations)
        pred_set = {v.rule_id for v in verdict.violations}
        for r in rules:
            y_true_by_rule[r].append(1 if r in exp_set else 0)
            y_pred_by_rule[r].append(1 if r in pred_set else 0)

    return {
        r: bootstrap_precision_recall_ci(
            y_true_by_rule[r],
            y_pred_by_rule[r],
            n_boot=n_boot,
            seed=seed + idx,
        )
        for idx, r in enumerate(rules)
    }


def _build_strata_map(generated_calls: list[GeneratedCall]) -> dict[str, str]:
    strata: dict[str, str] = {}
    for gen in generated_calls:
        if isinstance(gen.record, dict):
            cid = str(gen.record["call_id"])
            n_ev = len(gen.record.get("events", []))
            dnc = bool(gen.record.get("customer_on_dnc", False))
            bucket = "short" if n_ev <= 4 else ("medium" if n_ev <= 8 else "long")
            strata[cid] = f"dnc={dnc}:{bucket}"
    return strata


def _cmd_run(args: argparse.Namespace) -> int:
    loader = PolicyLoader(args.policy)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        jsonl_path = Path(args.input) if args.input else tmp / "sample_calls.jsonl"
        calls: list[GeneratedCall] = []
        injected_rules: Counter[str] = Counter()
        injected_malformed = 0

        if not args.input:
            calls = generate_dataset(
                count=args.count,
                seed=args.seed,
                split="eval",
                violation_rate=args.violation_rate,
                malformed_rate=args.malformed_rate,
                asr_noise_rate=args.asr_noise_rate,
            )
            write_jsonl(calls, jsonl_path)
            for c in calls:
                if c.expected_verdict == "UNVERIFIABLE":
                    injected_malformed += 1
                for r in c.expected_violations:
                    injected_rules[r] += 1

        db_path = Path(args.db) if args.db else tmp / "audit.db"
        with VerdictStore(db_path) as store:
            metrics = asyncio.run(
                run_pipeline(
                    records=iter_jsonl(jsonl_path),
                    store=store,
                    policy_loader=loader,
                    concurrency=args.concurrency,
                )
            )
            all_verdicts = store.get_all_verdicts()
            verdicts_by_id = {v.call_id: v for v in all_verdicts}
            detected_rules: Counter[str] = Counter()
            for v in all_verdicts:
                for viol in v.violations:
                    detected_rules[viol.rule_id] += 1

            risk_bound_info: dict[str, object] | None = None
            if not args.input:
                gt_by_id = {
                    str(c.record["call_id"]): c.expected_violations
                    for c in calls
                    if isinstance(c.record, dict)
                }
                sample_res = audit_pass_sample(
                    verdicts=all_verdicts,
                    ground_truth_violations_by_id=gt_by_id,
                    strata_by_id=_build_strata_map(calls),
                    sample_size=args.sample_size,
                    seed=args.seed,
                )
                risk_bound_info = sample_res.to_dict()

            write_report_html(
                args.report,
                store=store,
                metrics=metrics,
                risk_bound_info=risk_bound_info,
            )

        summary: dict[str, object] = {
            "total_calls": metrics.total_calls,
            "pass_count": metrics.pass_count,
            "violation_count": metrics.violation_count,
            "unverifiable_count": metrics.unverifiable_count,
            "elapsed_seconds": round(metrics.elapsed_seconds, 4),
            "policy_version": metrics.policy_version,
            "batch_verdict_hash": metrics.batch_verdict_hash,
            "report_path": str(args.report),
        }
        if not args.input:
            summary["asr_noise_rate"] = args.asr_noise_rate
            summary["per_rule_injected_vs_detected"] = {
                rule: {
                    "injected": injected_rules.get(rule, 0),
                    "detected": detected_rules.get(rule, 0),
                }
                for rule in ALL_RULES
            }
            summary["per_rule_confusion_matrix"] = compute_per_rule_confusion_matrix(
                calls, verdicts_by_id
            )
            summary["per_rule_pr_bootstrap_ci95"] = compute_per_rule_pr_with_ci(
                calls, verdicts_by_id, n_boot=1000, seed=args.seed
            )
            summary["malformed_injected_vs_unverifiable"] = {
                "injected": injected_malformed,
                "detected_unverifiable": metrics.unverifiable_count,
            }
            summary["stratified_sampler"] = risk_bound_info
        print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Voice agent compliance audit CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run audit pipeline on generated or input JSONL")
    run_p.add_argument("--count", type=int, default=10000, help="Synthetic calls to generate")
    run_p.add_argument("--seed", type=int, default=42, help="Generator RNG seed")
    run_p.add_argument(
        "--violation-rate",
        type=float,
        default=0.05,
        help="Fraction of synthetic calls with an injected violation (default 0.05)",
    )
    run_p.add_argument(
        "--malformed-rate",
        type=float,
        default=0.01,
        help="Fraction of synthetic calls that are malformed/empty/out-of-order (default 0.01)",
    )
    run_p.add_argument(
        "--asr-noise-rate",
        type=float,
        default=0.15,
        help="Probability of applying ASR word-drop/swap noise per eligible utterance (default 0.15)",
    )
    run_p.add_argument(
        "--sample-size",
        type=int,
        default=400,
        help="Stratified audit sample size from PASS calls (default 400)",
    )
    run_p.add_argument("--input", type=str, default=None, help="Optional input JSONL path")
    run_p.add_argument("--db", type=str, default=None, help="Optional SQLite DB output path")
    run_p.add_argument("--report", type=str, default="report.html", help="HTML report output path")
    run_p.add_argument("--policy", type=str, default=str(DEFAULT_POLICY_PATH), help="Policy YAML path")
    run_p.add_argument("--concurrency", type=int, default=4, help="Async worker count")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _cmd_run(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
