# Voice Agent Compliance Audit System

Problem 4 – AI Voice Agent Safety & Invariant Verification. See [SUBMISSION.md](SUBMISSION.md) for the technical write-up.

Offline, deterministic compliance audit pipeline for AI finance collections voice calls (100k+ calls/day).

## Quickstart

Headline one-command Docker run (`--network none` at runtime):

```bash
docker build -t voice-agent-audit . && docker run --rm --network none voice-agent-audit
```

Expected output (default run: 10,000 synthetic calls, `seed=42`, `5%` violations, `1%` malformed, `15%` ASR noise; `report.html` stays inside the container unless `/out` is mounted):

```json
{
  "total_calls": 10000,
  "pass_count": 9371,
  "violation_count": 527,
  "unverifiable_count": 102,
  "policy_version": "1.0.3",
  "batch_verdict_hash": "bfbba44ef6e1fea13b9217af574f0b9c7a009c726cf5e7e5cda06b46552fb8e3",
  "report_path": "report.html"
}
```

Run tests inside Docker:

```bash
docker run --rm voice-agent-audit pytest -q -p no:cacheprovider
```

Run with a mounted input/output folder using `--input` (Docker `--input` mount example not yet verified in CI; CLI `--input` verified locally on Python 3.11.18):

Bash:
```bash
docker run --rm --network none -v "$(pwd)/data:/data" -v "$(pwd)/out:/out" voice-agent-audit \
  python -m src.cli run --input /data/calls.jsonl --db /out/audit.db --report /out/report.html
```

PowerShell:
```powershell
docker run --rm --network none -v "${PWD}\data:/data" -v "${PWD}\out:/out" voice-agent-audit `
  python -m src.cli run --input /data/calls.jsonl --db /out/audit.db --report /out/report.html
```

Local Python 3.11 commands:

```bash
pip install -r requirements.txt
make run       # compile, run tests, audit 10k eval calls, write report.html
make test      # run full pytest + hypothesis suite
make bench     # 100k calls x 3 runs, Clopper-Pearson 95% CIs, dual Poisson burst tests
```

## Architecture

```mermaid
flowchart LR
    In["JSONL Call Stream"] --> Q["Async Queue (maxsize=2048, workers=4)"]
    Q --> Norm["Normalize & Fail-Closed Validator"]
    Norm -->|malformed / empty / out-of-order / post-call_end| Unv["Verdict: UNVERIFIABLE"]
    Norm -->|valid CallRecord| T1["Tier 1: TF-IDF + LogReg (R5, R6 Distress)"]
    Norm -->|valid CallRecord| T0["Tier 0: Temporal Monitors (R1-R7)"]
    T1 -->|R6 distress seqs| T0
    T0 --> Merge["Merge Violations by Rule & Hash"]
    T1 --> Merge
    Merge --> T2["Tier 2: Mock LLM Judge (Off by Default)"]
    T2 --> DB["SQLite Verdict Store (Idempotent on call_id, seq)"]
    Unv --> DB
    DB --> Sampler["Stratified Sampler (PASS Calls: Rule of Three / Clopper-Pearson)"]
    DB --> Report["Static report.html"]
```

## Input JSONL Schema

One JSON object per line:

| Field | Type | Constraints |
|---|---|---|
| `call_id` | `string` | Non-empty; missing/malformed lines get `malformed:L<line>:<sha256_12>` |
| `start_time` | `string` | ISO-8601 with explicit timezone offset (customer local time for R1) |
| `customer_on_dnc` | `boolean` | Strict boolean (`true` / `false`) |
| `events` | `array` | Non-empty; ordered by strictly increasing `seq` and non-decreasing `ts >= start_time`; no events after `call_end` |
| `events[].seq` | `integer` | Non-negative integer |
| `events[].ts` | `string` | ISO-8601 with explicit timezone offset |
| `events[].speaker` | `string` | `agent \| customer \| system` |
| `events[].type` | `string` | `utterance \| identity_verified \| handoff \| call_end` |
| `events[].text` | `string` | Transcript text (`""` for system events) |
| `events[].asr_confidence` | `float` | Finite value in `[0.0, 1.0]` |

## Verdict Output & SQLite Storage

- **Canonical Verdict JSON** (`VerdictRecord.canonical_dict()` in `src/schema.py`):
  - `call_id` (`string`)
  - `verdict` (`"PASS" | "VIOLATION" | "UNVERIFIABLE"`)
  - `violations` (`list` of `{ "rule_id": string, "evidence_seq": list[int] }`, sorted by `(rule_id, evidence_seq)`)
  - `policy_version` (`string`)
- **SQLite Tables** (`VerdictStore` in `src/store.py`; if `--db` is omitted in `src.cli run`, a temporary DB is created and discarded after writing `report.html`):
  - `events` (`PRIMARY KEY (call_id, seq)`): `call_id TEXT NOT NULL`, `seq INTEGER NOT NULL`, `ts TEXT NOT NULL`, `speaker TEXT NOT NULL`, `type TEXT NOT NULL`, `text TEXT NOT NULL`, `asr_confidence REAL NOT NULL`
  - `verdicts` (`PRIMARY KEY (call_id)`): `call_id TEXT PRIMARY KEY`, `verdict TEXT NOT NULL`, `violations_json TEXT NOT NULL`, `policy_version TEXT NOT NULL`, `verdict_hash TEXT NOT NULL`, `reason TEXT`, `updated_at TEXT NOT NULL`

## Change a Policy

Edit `src/policies/policy.yaml` and bump `policy_version`. `PolicyLoader` checks `mtime_ns` and content SHA-256 and snapshots the policy once at the start of each batch, so edits apply cleanly from the next batch without splitting versions mid-batch.

## Oracle vs. Tier 0 Monitors

`src/monitors/oracle.py` and `src/monitors/tier0.py` use **independent evaluation logic with shared patterns/helpers**: both read rule patterns and thresholds from `src/policies/policy.yaml` (`CompiledPolicy`), and share no code imports (`tier0.py` runs incremental single-pass state machines; `oracle.py` runs brute-force sequence slicing).

## Burst Behavior (Measured)

Tested with `queue_maxsize=2048` and `worker_count=4` on Windows native Python 3.11.18:
- **Absorption (`100/s -> 1000/s -> 100/s`)**: The `1000/s` spike exceeds the sustained throughput (`~604 calls/s` median, measured `603.68 calls/s`), so the queue builds and then drains (`1,239` arrivals == `1,239` verdicts, `0` dropped, `0` blocked producer puts, `max_queue_depth_during_spike=464`, `0.7606s` drain after spike, `e2e p99=764.03ms`).
- **Saturation/Backpressure (`1000/s -> 10000/s -> 1000/s`)**: `5,820` arrivals == `5,820` verdicts, `0` dropped, `752` blocked producer puts at the `2048` queue ceiling, `4.935s` drain after spike, `e2e p99=5390.60ms`.

## Known Limitations

- Metrics are on synthetic data with injected prevalence ~5%, so real-world precision for R5/R6 would be lower.
- The sampler bound (`0.0075` on `n=400`) covers `PASS` calls only and is measured against generator labels.
- Tier 1 is a demonstrator trained on ~400 synthetic rows; Tier 0 carries the hard guarantees.
- Tier 1 false positives were observed in earlier error dumps (e.g., ASR word drops/swaps on benign turns).
- The 30 out-of-template phrases have only 8 positives each (small `n`).
- Regex/negation heuristics can miss paraphrases.
- R1 treats the `start_time` offset as customer-local time with no DST modeling.
- Hinglish is not supported.
- Tier 2 LLM judge is an offline mock disabled by default; contiguous 12-digit numbers trigger R7 without Verhoeff checksum validation; SQLite WAL uses a single writer task.
