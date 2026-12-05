# Submission Report: Voice Agent Compliance Audit System

- **Repository**: `<REPO_URL>`
- **Commit SHA**: `<COMMIT_SHA>`
- **Policy Version**: `1.0.3`
- **Runtime**: Python `3.11`, offline, pinned `requirements.txt`

## 1. Architecture & Pipeline
JSONL calls flow through an `asyncio.Queue` (`maxsize=2048`, `worker_count=4`): `normalize_call` -> Tier 1 (`src/monitors/tier1.py`) -> Tier 0 (`src/monitors/tier0.py`) -> optional Tier 2 (`src/monitors/tier2.py`, disabled by default) -> batched SQLite WAL `VerdictStore` (`src/store.py`). Persistence is idempotent on `(call_id, seq)`, emitting one canonical verdict per `call_id` (`PASS`, `VIOLATION`, `UNVERIFIABLE`) and a SHA-256 `batch_verdict_hash`.

## 2. Versioned Hot-Reloadable Policies
Rules `R1`–`R7` live in `src/policies/policy.yaml` and reload via `PolicyLoader` (`mtime_ns` + SHA-256). Each batch snapshots the policy once at start so concurrent workers never split versions. `R1` derives customer local time directly from the timezone offset embedded in `start_time` (naive timestamps fail closed as `UNVERIFIABLE`).

## 3. Tier 0 Monitors & Brute-Force Oracle
Tier 0 enforces `R1` (08:00–19:00 local time), `R2` (DNC/stop within 2 turns), `R3` (AI + recording disclosure within 3 turns before account info), `R4` (no account details before `identity_verified`), `R5` (deterministic claims), `R6` (human request -> `handoff` within 2 turns), and `R7` (Luhn-checked card digits, spoken digits including `double`/`triple`, SSN, Aadhaar, PAN). `oracle.py` uses **independent evaluation logic with shared patterns/helpers** (reading the same `policy.yaml` patterns with zero imports from `tier0.py`) and matches Tier 0 across 300 Hypothesis property tests; 300 malformed-JSON Hypothesis fuzz tests never crashed or returned `PASS`.

## 4. Tier 1 Classifiers & Disjoint Eval Results
Tier 1 fits two `scikit-learn` `FeatureUnion` (`word` 1–3 + `char_wb` 3–5 TF-IDF) + `LogisticRegression` models strictly on the `train` pool with 5x ASR-noise augmentation (`cold_fit=0.0859s`):
- **R5 model**: `246` rows (`96` positive, `150` negative), `4,384` features (`1,599` word + `2,785` char).
- **R6 distress model**: `150` rows (`60` positive, `90` negative), `2,536` features (`792` word + `1,744` char).

On 10k held-out `eval` calls (`seed=42`, `5%` violation, `1%` malformed, `15%` ASR noise, `15.85s`, hash `bfbba44ef6e1fea13b9217af574f0b9c7a009c726cf5e7e5cda06b46552fb8e3`), `R1`–`R4`, `R7` achieved `1.0` P/R; `R5` (`36`) P `0.75` (`[0.604, 0.8636]`, `12` FPs), R `1.0` (`[0.9026, 1.0]`); `R6` (`80`) P `0.8247` (`[0.7343, 0.8945]`, `17` FPs), R `1.0` (`[0.9549, 1.0]`). On 30 unseen hand-written phrases: `R5` P `0.889`/R `1.000`, `R6` P `1.000`/R `1.000`.

## 5. Stratified Sampling & Residual Risk Bound
`src/sampler.py` draws `n=400` calls proportionally across strata `dnc={customer_on_dnc}:{short(<=4)|medium(5..8)|long(>=9)}` over **PASS calls only**. Both 10k (`9,371` PASS) and 100k (`93,688` PASS; `100` long, `300` medium) had `0` residual violations against generator labels, yielding a `0.0075` (`0.75%`) 95% upper bound via Rule of Three (`3/n`).

## 6. 100k Benchmark & Dual Burst Tests
Measured on **Windows native (not Linux/Docker)** (`Windows-10-10.0.26200-SP0`, Python `3.11.18`, Intel64 16 logical CPUs, `15.71 GB` RAM):
- **3 × 100,000 calls** (`hashes_identical=true`, `ece63295731123413206b6bd16faa2ad09dd30856b5a16a1e92f4b690e5fc077`): median throughput `603.68` calls/s (`[566.07, 646.06]`), median elapsed `165.6511s` (`[154.7852, 176.6557]`).
- **Tier 0 latency**: `p50` `0.8405ms` (`[0.8154, 0.848]`), `p95` `1.6398ms` (`[1.4993, 1.9427]`), `p99` `2.263ms` (`[1.9092, 3.2622]`).
- **Tier 1 latency**: `p50` `0.4327ms` (`[0.4189, 0.4351]`), `p95` `0.8949ms` (`[0.7838, 1.0481]`), `p99` `1.3522ms` (`[1.0036, 1.9001]`).
- **100k Clopper-Pearson 95% CIs**: `R1`–`R4`, `R7` `1.0` P/R; `R5` (`414`) P `0.6854` (`[0.6467, 0.7223]`), R `1.0` (`[0.9911, 1.0]`), **`190` FPs (`190.0` per 100k calls)**; `R6` (`787`) P `0.8189` (`[0.7931, 0.8428]`), R `1.0` (`[0.9953, 1.0]`), **`174` FPs (`174.0` per 100k calls)**.
- **Absorption burst (`100/s -> 1000/s -> 100/s`)**: `1,239` arrivals == `1,239` verdicts, `0` dropped, `0` blocked producer puts, max/mean spike depth `464`/`280.07`, end depth `0`, drain `0.7606s`, `p50`/`p95`/`p99` `392.99`/`749.60`/`764.03ms`.
- **Saturation test (`1000/s -> 10000/s -> 1000/s`)**: `5,820` arrivals == `5,820` verdicts, `0` dropped, `752` blocked producer puts at `maxsize=2048`, max/mean spike depth `2048`/`1311.11`, end depth `0`, drain `4.935s`, `p50`/`p95`/`p99` `2937.44`/`5267.02`/`5390.60ms`.

## 7. Known Limitations
- Metrics are on synthetic data with injected prevalence ~5%, so real-world precision for R5/R6 would be lower.
- The sampler bound covers `PASS` calls only and is measured against generator labels.
- Tier 1 false positives come from template artifacts (plus ASR word drops/swaps).
- Hinglish is not supported.
- Tier 2 mock is disabled by default; bare 12-digit IDs skip Verhoeff validation; SQLite WAL uses one writer.

## 8. AI Audit Log
- **Negated AI disclosure passed R3**: `"I'm not an AI agent"` initially satisfied `R3`; fixed with a pre-match negation guard.
- **Clause-wide negation guard silenced real triggers**: Full-clause scanning suppressed unpunctuated `"I can't take this anymore stop calling me"` and `"I don't know what to do let me talk to a real person"`; fixed by scoping negation to the local 3-token window.
- **Oracle shared helper regexes with tier0**: `oracle.py` initially imported helper matchers from `tier0.py`; removed all `tier0` imports (verified via AST test), keeping only shared YAML patterns.
