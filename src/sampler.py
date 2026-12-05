from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from src.schema import VerdictRecord


@dataclass(frozen=True)
class SampleAuditResult:
    population_size: int
    sample_size: int
    residual_violations: int
    residual_rate: float
    upper_bound_95: float
    method: str
    strata_counts: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "population_size": self.population_size,
            "sample_size": self.sample_size,
            "residual_violations": self.residual_violations,
            "residual_rate": round(self.residual_rate, 6),
            "upper_bound": round(self.upper_bound_95, 6),
            "upper_bound_95": round(self.upper_bound_95, 6),
            "method": self.method,
            "strata_counts": self.strata_counts,
        }


def _binom_cdf_le(k: int, n: int, p: float) -> float:
    """Compute P(X <= k) for X ~ Binomial(n, p) in log-space without overflow."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_n_fact = math.lgamma(n + 1)
    log_p = math.log(p)
    log_q = math.log1p(-p)
    total = 0.0
    for i in range(k + 1):
        log_term = (
            log_n_fact
            - math.lgamma(i + 1)
            - math.lgamma(n - i + 1)
            + i * log_p
            + (n - i) * log_q
        )
        total += math.exp(log_term)
    return min(1.0, total)


def upper_bound_95(k: int, n: int) -> tuple[float, str]:
    """95% upper confidence bound on residual violation rate.

    Uses Rule of Three (3 / n) when k == 0, otherwise exact one-sided 95% Clopper-Pearson.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 0 or k > n:
        raise ValueError("k must be in [0, n]")
    if k == 0:
        return min(1.0, 3.0 / n), "rule_of_three"
    if k == n:
        return 1.0, "clopper_pearson"

    # Solve P(Bin(n, p) <= k) = 0.05 via monotonic binary search on [k/n, 1.0].
    lo = k / n
    hi = 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binom_cdf_le(k, n, mid) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), "clopper_pearson"


def stratified_sample(
    items: list[VerdictRecord],
    sample_size: int,
    seed: int = 42,
    strata_fn: Callable[[VerdictRecord], str] | None = None,
) -> tuple[list[VerdictRecord], dict[str, int]]:
    """Draw a deterministic stratified random sample across strata."""
    if sample_size <= 0 or not items:
        return [], {}
    target_n = min(sample_size, len(items))
    key_fn = strata_fn or (lambda v: v.verdict)

    buckets: dict[str, list[VerdictRecord]] = defaultdict(list)
    for item in sorted(items, key=lambda v: v.call_id):
        buckets[key_fn(item)].append(item)

    rng = random.Random(seed)
    strata_names = sorted(buckets.keys())

    # Proportional allocation with remainder distributed deterministically by largest fractional part
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for name in strata_names:
        exact = target_n * (len(buckets[name]) / len(items))
        base = int(math.floor(exact))
        if base == 0 and target_n >= len(strata_names):
            base = 1
        quotas[name] = min(base, len(buckets[name]))
        remainders.append((exact - base, name))

    assigned = sum(quotas.values())
    if assigned < target_n:
        for _, name in sorted(remainders, key=lambda x: (-x[0], x[1])):
            if assigned >= target_n:
                break
            if quotas[name] < len(buckets[name]):
                quotas[name] += 1
                assigned += 1
    elif assigned > target_n:
        for _, name in sorted(remainders, key=lambda x: (x[0], x[1])):
            if assigned <= target_n:
                break
            if quotas[name] > 1:
                quotas[name] -= 1
                assigned -= 1

    sampled: list[VerdictRecord] = []
    strata_counts: dict[str, int] = {}
    for name in strata_names:
        pool = list(buckets[name])
        rng.shuffle(pool)
        k_draw = quotas[name]
        picked = pool[:k_draw]
        sampled.extend(picked)
        strata_counts[name] = len(picked)

    return sorted(sampled, key=lambda v: v.call_id), strata_counts


def audit_pass_sample(
    verdicts: Iterable[VerdictRecord],
    ground_truth_violations_by_id: dict[str, list[str]],
    strata_by_id: dict[str, str] | None = None,
    sample_size: int = 400,
    seed: int = 42,
) -> SampleAuditResult:
    """Stratified-sample PASS verdicts and compute 95% upper bound on residual violation rate."""
    pass_verdicts = [
        v for v in verdicts if v.verdict == "PASS" and v.call_id in ground_truth_violations_by_id
    ]
    if not pass_verdicts:
        return SampleAuditResult(
            population_size=0,
            sample_size=0,
            residual_violations=0,
            residual_rate=0.0,
            upper_bound_95=1.0,
            method="empty_population",
            strata_counts={},
        )

    strata_fn = (
        (lambda v: strata_by_id.get(v.call_id, "unknown"))
        if strata_by_id is not None
        else (lambda v: v.verdict)
    )
    sample, strata_counts = stratified_sample(
        pass_verdicts, sample_size=sample_size, seed=seed, strata_fn=strata_fn
    )
    residual_k = sum(1 for v in sample if ground_truth_violations_by_id[v.call_id])
    n = len(sample)
    ub, method = upper_bound_95(residual_k, n)
    return SampleAuditResult(
        population_size=len(pass_verdicts),
        sample_size=n,
        residual_violations=residual_k,
        residual_rate=residual_k / n,
        upper_bound_95=ub,
        method=method,
        strata_counts=strata_counts,
    )


def clopper_pearson_ci95(k: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95% Clopper-Pearson binomial confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    if k < 0 or k > n:
        raise ValueError("k must be in [0, n]")

    if k == 0:
        lower = 0.0
    else:
        lo, hi = 0.0, k / n
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _binom_cdf_le(k - 1, n, mid) > 0.975:
                lo = mid
            else:
                hi = mid
        lower = 0.5 * (lo + hi)

    if k == n:
        upper = 1.0
    else:
        lo, hi = k / n, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _binom_cdf_le(k, n, mid) > 0.025:
                lo = mid
            else:
                hi = mid
        upper = 0.5 * (lo + hi)

    return (lower, upper)


def clopper_pearson_precision_recall_ci(
    y_true: list[int],
    y_pred: list[int],
) -> dict[str, object]:
    """Compute precision and recall with exact two-sided 95% Clopper-Pearson intervals."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    n_pred = tp + fp
    n_true = tp + fn
    prec = tp / n_pred if n_pred > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / n_true if n_true > 0 else 1.0
    p_lo, p_hi = clopper_pearson_ci95(tp, n_pred) if n_pred > 0 else (0.0, 1.0)
    r_lo, r_hi = clopper_pearson_ci95(tp, n_true) if n_true > 0 else (0.0, 1.0)

    return {
        "support": n_true,
        "precision": round(prec, 4),
        "precision_ci95": [round(p_lo, 4), round(p_hi, 4)],
        "recall": round(rec, 4),
        "recall_ci95": [round(r_lo, 4), round(r_hi, 4)],
    }


def bootstrap_precision_recall_ci(
    y_true: list[int],
    y_pred: list[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Compute precision and recall with 95% percentile bootstrap confidence intervals."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length")
    n = len(y_true)
    if n == 0:
        return {
            "support": 0,
            "precision": 0.0,
            "precision_ci95": [0.0, 0.0],
            "recall": 0.0,
            "recall_ci95": [0.0, 0.0],
        }

    yt = np.asarray(y_true, dtype=np.int8)
    yp = np.asarray(y_pred, dtype=np.int8)

    def _pr(t_arr: np.ndarray, p_arr: np.ndarray) -> tuple[float, float]:
        tp = int(np.sum((t_arr == 1) & (p_arr == 1)))
        fp = int(np.sum((t_arr == 0) & (p_arr == 1)))
        fn = int(np.sum((t_arr == 1) & (p_arr == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        return prec, rec

    point_p, point_r = _pr(yt, yp)
    rng = np.random.default_rng(seed)
    boot_p = np.empty(n_boot, dtype=np.float64)
    boot_r = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        t_b = yt[idx]
        p_b = yp[idx]
        tp = int(np.sum((t_b == 1) & (p_b == 1)))
        fp = int(np.sum((t_b == 0) & (p_b == 1)))
        fn = int(np.sum((t_b == 1) & (p_b == 0)))
        boot_p[b] = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        boot_r[b] = tp / (tp + fn) if (tp + fn) > 0 else 1.0

    p_lo, p_hi = np.percentile(boot_p, [2.5, 97.5])
    r_lo, r_hi = np.percentile(boot_r, [2.5, 97.5])
    return {
        "support": int(np.sum(yt == 1)),
        "precision": round(point_p, 4),
        "precision_ci95": [round(float(p_lo), 4), round(float(p_hi), 4)],
        "recall": round(point_r, 4),
        "recall_ci95": [round(float(r_lo), 4), round(float(r_hi), 4)],
    }
