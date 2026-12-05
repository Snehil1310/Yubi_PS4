Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: Snehil Srijan
Institution & Roll Identifier: VIT Vellore | 23BBS0134
GitHub Repository Link: https://github.com/Snehil1310/Yubi_PS4
Target Commit Hash: 413d362a1e84e0d2b999f868662c9d20befde8f7
Code frozen at 413d362; later commits change only SUBMISSION.md.

## 1. Problem Definition
Finance collections voice agents handling 100k calls/day must satisfy timing, DNC, disclosure, verification, claim, escalation, and PII rules (`R1`–`R7`). Evaluating every transcript via LLM offline is infeasible due to latency, cost, and non-determinism; the auditor must evaluate calls deterministically while failing closed on malformed input.

## 2. Solution Approach with usecase
An analyst feeds JSONL transcripts, runs `make run` or Docker (`--network none`), inspects `report.html` for per-rule rates and the 95% residual risk bound, and drills into flagged `call_id` evidence. Editing `src/policies/policy.yaml` and bumping `policy_version` hot-reloads rules on the next batch via `PolicyLoader` without restart. Tiered filtering (Tier 0 + linear Tier 1 on all calls, optional disabled Tier 2 mock) avoids LLM-judging everything; fail-closed `UNVERIFIABLE` prevents silent `PASS`.

## 3. User Interface Design
Static `report.html` (no server/assets) shows policy version, batch totals, hash, 95% risk bound, per-rule rates, and 25 evidence rows.

## 4. System Architecture & Technical Approach
Records traverse an `asyncio.Queue` (`maxsize=2048`, 4 workers) through Tier 1 (`tier1.py`), Tier 0 (`tier0.py`), disabled `MockLLMJudge`, and SQLite WAL (`VerdictStore`, idempotent on `(call_id, seq)`). Rules express past-time temporal properties—e.g., `R4`: `always(account_info -> earlier identity_verified)`—via `O(n)` finite-state monitors. Tier 1 fits offline `scikit-learn` TF-IDF (`word` 1–3 + `char_wb` 3–5) + `LogisticRegression` on `train` templates (`R5`: 246 rows, 4,384 features; `R6` distress: 150 rows, 2,536 features), compiled to an exact linear scorer (`max_diff` `7.77e-16`). Stratified sampling (`n=400`, `PASS` calls) yields the 95% upper bound via Rule of Three (`3/n` at `k=0`; Clopper-Pearson `1-0.05^(1/n)`) and Clopper-Pearson for `k>0`.

## 5. Invariants, Concurrency & Edge Conditions
97 pytest tests enforce: (1) one verdict per `call_id` (`arrivals == verdicts`); (2) identical `batch_verdict_hash` (`bfbba44e...`, 10k `eval`) across workers `1-16`, shuffled order, repeated runs, and Windows native vs Docker (`python:3.11.11-slim`, Linux, `--network none`); (3) `UNVERIFIABLE` on malformed, empty, out-of-order, or post-`call_end` events; (4) valid `evidence_seq`; (5) Tier 0 matches the brute-force oracle on 300 Hypothesis inputs, while 300 malformed fuzz cases never crash or `PASS`. Edge cases: 1-turn, duplicates, split-turn, timezones, ASR noise.

Limitations: ~5% synthetic violations inflate `R5`/`R6` precision; `0.0075` bound covers `PASS` calls against generator labels; Tier 1 FPs observed in earlier error dumps; regex/negation misses paraphrases; `R1` ignores DST; Hinglish unsupported.

## 6. Empirical Benchmarks
Windows native (`Windows-10-10.0.26200-SP0`, Python `3.11.18`, 16 CPUs, `15.71 GB` RAM), synthetic `eval` data (5% violations, 1% malformed, 15% ASR noise):
- **100k × 3 runs**: median throughput `603.68` calls/s (`[566.07, 646.06]`); Tier 0 `p50/p95/p99` `0.8405/1.6398/2.263ms`; Tier 1 `0.4327/0.8949/1.3522ms`.
- **100k Clopper-Pearson 95% CIs**: `1.0` P/R on `R1`–`R4`, `R7` against generator ground truth on synthetic data; `R5` (`414`) P `0.6854`/R `1.0` (`190` FPs/100k); `R6` (`787`) P `0.8189`/R `1.0` (`174` FPs/100k).
- **30 phrases outside generator templates** (`8` positives each for `R5` and `R6_distress`, small `n`): `R5` P `0.889`/R `1.000`; `R6` P `1.000`/R `1.000`.
- **Burst tests**: `100/s->1000/s->100/s`: `1,239` arrivals==verdicts, `0` blocked, max depth `464`, drain `0.7606s`, `p99=764.03ms`. `1000/s->10000/s->1000/s` (saturation): spike exceeds throughput, queue builds to `2048` (`752` blocked, `0` dropped), drains in `4.935s` (`p99=5390.60ms`).

## 7. Trade-Off Analysis & Scalability Limits
`603.68` calls/s (~52M/day) vs ~1.2/s required means CPU and SQLite are not the 10x bottleneck. What scales is review load: `364` Tier 1 false flags/100k (`190` R5 + `174` R6) equals ~3,640/day at 1M/day (synthetic rates). Remediation: route Tier 1 hits to review or a distilled judge while Tier 0 remains hard fail; partition by `call_id` over Kafka with Postgres/ClickHouse. Trade-offs: regex/state-machine determinism vs paraphrase coverage; hot-reloadable policy vs reproducibility (`policy_version` stored per verdict, one snapshot per batch).

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) and Gemini (Google), used for design, code generation, test writing and review. Incidents caught via AI-assisted review in AI-generated code:
(a) Negated AI disclosure (`"I'm not an AI agent"`) passed `R3` (missing polarity); fixed with pre-match negation guard and regression test.
(b) Clause-wide guard missed punctuation-free ASR, suppressing `"I can't take this anymore stop calling me"` (scope too wide); fixed with 3-token window and tests.
(c) 15 of 16 hardening tests failed initially (US/ASCII patterns missed curly apostrophes, INR/Aadhaar/PAN, spoken digits, post-`call_end`, non-Luhn 14-digit ref); fixed via unicode normalization, Luhn, Indian patterns, `UNVERIFIABLE` post-`call_end`.
(d) Oracle imported `tier0` helpers and shares YAML patterns, proving consistency not spec correctness; removed imports (AST test), reworded to `"independent evaluation logic, shared patterns"`, checked spec against generator truth.
(e) Bootstrap CI gave `[1.0, 1.0]` at zero errors; replaced with Clopper-Pearson.
(f) Initial burst test started above sustained throughput; re-run as `100/s->1000/s->100/s` (absorption), keeping old run as saturation test.
