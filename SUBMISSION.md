# Problem 4 – AI Voice Agent Safety & Invariant Verification

- **Candidate Name**: Snehil Srijan
- **Institution & Roll Identifier**: VIT Vellore | 23BBS0134
- **GitHub Repository Link**: https://github.com/Snehil1310/Yubi_PS4
- **Target Commit Hash**: `4228afa9104f1b781f7c8485cd6b0fbbd3e542ac`
- *Code frozen at `4228afa`; later commits change only `SUBMISSION.md` and `README.md`.*

## 1. Problem Definition

Collections voice agents (100k calls/day) must obey timing, DNC, disclosure, verification, claim, escalation, and PII rules (`R1`–`R7`). Offline LLM judging is infeasible; auditing must be deterministic and fail closed.

## 2. Solution Approach with usecase

Analysts feed JSONL transcripts via `make run` or Docker (`--network none`), inspect `report.html` (rates, 95% bound), and drill into `call_id` evidence. Bumping `policy_version` in `policy.yaml` hot-reloads via `PolicyLoader`. Tier 0+Tier 1 (disabled Tier 2 mock) filters calls; `UNVERIFIABLE` prevents silent `PASS`.

## 3. User Interface Design

Static `report.html` shows policy version, totals, hash, 95% risk bound, rule rates, and 25 evidence rows.

## 4. System Architecture & Technical Approach

Queue: `asyncio.Queue` (`maxsize=2048`, 4 workers):
- **Tier 1**: TF-IDF (`word` 1–3, `char_wb` 3–5)+`LogisticRegression` on `train` (`R5` 282 rows/4,608 feats; `R6` 234/3,011), exact linear scorer (`max_diff` `7.77e-16`).
- **Tier 0**: Past-time `O(n)` temporal monitors—`R4`: `always(account_info -> earlier identity_verified)`.
- **Tier 2/Store**: Disabled `MockLLMJudge`; SQLite WAL (`VerdictStore`, `(call_id,seq)` idempotent).

Stratified `PASS` sampling (`n=400`) gives 95% UB via Rule of Three (`3/n`, `k=0`; `1-0.05^(1/n)`) or Clopper-Pearson (`k>0`).

## 5. Invariants, Concurrency & Edge Conditions

107 pytest tests enforce:
1. `arrivals == verdicts` per `call_id`.
2. Identical `batch_verdict_hash` (`77b97a00...`, 10k `eval`: 9,398/500/102 `PASS`/`VIOLATION`/`UNVERIFIABLE`; `7a401a30...`, 100k) across workers `1-16`, shuffled order, repeats.
3. `UNVERIFIABLE` on malformed/empty/out-of-order/post-`call_end` events.
4. Valid `evidence_seq` pointing to stored events.
5. Tier 0 matches oracle across 300 Hypothesis inputs; 300 fuzz cases never crash/`PASS`. Cases: 1-turn, duplicates, split-turn, timezones, ASR noise.

**Limitations**: ~5% synthetic violations inflate `R5`/`R6` P; `0.0075` bound covers `PASS` calls vs generator labels; Tier 1 FPs observed in earlier error dumps; implicit hardship statements can be missed by Tier 1 (one author line scored `0.49` vs threshold `0.5`); regex/negation misses paraphrases; `R1` ignores DST; Hinglish unsupported.

## 6. Empirical Benchmarks

Windows native (`Windows-10-10.0.26200-SP0`, Python `3.11.18`, 16 CPUs, `15.71 GB` RAM), `eval` (5% violations, 1% malformed, 15% ASR noise):

- **100k × 3** (`7a401a30...`): median `331.3` calls/s (`[306.4,346.0]`); Tier 0 `p50/p95/p99` `1.3887/3.4653/5.4107ms`; Tier 1 `0.8037/2.1233/3.5398ms`. An earlier session on the same laptop and Tier 0 code measured 603.68 calls/s, so expect ~2x load variance.
- **100k Clopper-Pearson 95%**: `1.0` P/R on `R1`–`R4`, `R7` vs generator truth (`≥0.9912` LB); `R5` (`414`) P `0.9904` `[0.9757,0.9974]`/R `1.0` `[0.9911,1.0]` (`4` FPs/100k); `R6` (`787`) P `0.9764` `[0.9634,0.9857]`/R `1.0` `[0.9953,1.0]` (`19` FPs/100k).
- **Sampler**: 0 residual violations (`n=400` `PASS`), 95% UB `0.0075`.
- **30 unseen phrases** (`8` pos each, `R5`/`R6`, small `n`): `R5` `0.889/1.000`; `R6` `1.000/1.000` (P/R).
- **Author-written lines (`n=10`)**: `0/7` benign false flags; `2/3` trouble lines caught (explicit human request via Tier 0 regex; implicit hardship `1/2` via Tier 1); small `n`.
- **Burst (`100->1000->100/s`)**: `1,241` arrivals==verdicts, `0` blocked, max depth `410`, drain `0.6672s`, `p99=675.31ms`.
- **Saturation (`1000->10000->1000/s`)**: `5,164` calls, depth `2048` (`561` blocked, `0` dropped), drain `5.7866s`, `p99=7280.00ms`.

## 7. Trade-Off Analysis & Scalability Limits

- **10x Bottleneck**: `331.3` calls/s (~28.6M/day) vs ~1.2/s required: CPU/SQLite do not bottleneck. Review load scales: `23` Tier 1 FPs/100k (`4` R5+`19` R6) equals ~230/day at 1M/day (synthetic rates).
- **Remediation**: Route Tier 1 hits to review/distilled judge; Tier 0 stays hard fail; partition `call_id` over Kafka+Postgres/ClickHouse.
- **Trade-offs**: Regex/state-machine determinism vs paraphrase coverage; hot-reloadable policy vs reproducibility (`policy_version` per verdict, one snapshot/batch).

## 8. AI Assistance Audit Log

**Tools**: Claude (Anthropic) and Gemini (Google), used for design, code generation, test writing and review.

Incidents caught via AI-assisted review in AI-generated code:
- **(a) Negated AI disclosure**: `"I'm not an AI agent"` passed `R3` (missing polarity); fixed with pre-match negation guard and regression test.
- **(b) Clause-wide guard**: Missed punctuation-free ASR, suppressing `"I can't take this anymore stop calling me"` (scope too wide); fixed with 3-token window and tests.
- **(c) 15/16 hardening failures**: US/ASCII patterns missed curly apostrophes, INR/Aadhaar/PAN, spoken digits, post-`call_end`, non-Luhn 14-digit ref; fixed via unicode normalization, Luhn, Indian patterns, `UNVERIFIABLE` post-`call_end`.
- **(d) Oracle independence overstated**: Imported `tier0` helpers and shares YAML patterns, proving consistency not spec correctness; removed imports (AST test), reworded to `"independent evaluation logic, shared patterns"`, checked spec against generator truth.
- **(e) Bootstrap CI**: Gave `[1.0, 1.0]` at zero errors; replaced with Clopper-Pearson.
- **(f) Burst baseline**: Initial test started above sustained throughput; re-run as `100/s->1000/s->100/s` (absorption), keeping old run as saturation test.
- **(g) Benign payment promise flagged**: Author-written clean call was flagged `R6`: Tier 1 training negatives lacked benign payment promises. Fixed by adding train negatives with a regression test. The later drop in eval false positives is not held-out evidence because some train negatives were informed by earlier false-positive dumps.
