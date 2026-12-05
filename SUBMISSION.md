# Submission Notes

## Phase 1 Implemented
- Pydantic schema and fail-closed normalization (`src/schema.py`)
- Hot-reloadable, versioned YAML policy loader (`src/policies/policy.yaml`, `src/policies/loader.py`), snapshotted once per batch
- Tier 0 temporal monitors for R1-R4, R6 (human handoff), and R7 (`src/monitors/tier0.py`); R1 derives customer local time directly from the timezone offset in `start_time` (no server-TZ conversion; naive timestamps fail closed)
- Independent slow brute-force reference oracle (`src/monitors/oracle.py`) with zero code/word-list imports from `tier0.py`
- Idempotent SQLite store (`src/store.py`)
- Async queue pipeline (`src/pipeline.py`)
- Seeded synthetic generator with disjoint train/eval template pools and configurable violation/malformed rates (`src/generator.py`)
- Static HTML report writer & CLI (`src/report.py`, `src/cli.py`)
- Unit, 15 unseen paraphrase, oracle-property, invariant, metamorphic, and edge-case tests (`tests/`)

## Phase 2 Implemented
- Tier 1 offline TF-IDF (word 1-3 + char_wb 3-5) + LogisticRegression classifiers for R5 prohibited claims and R6 customer distress (`src/monitors/tier1.py`), trained strictly on the `train` template pool and evaluated on the disjoint `eval` pool
- Optional Tier 2 `LLMJudge` protocol and offline `MockLLMJudge`, disabled by default (`src/monitors/tier2.py`)
- Synthetic ASR noise injection (`apply_asr_noise`: word drops, adjacent word swaps, degraded `asr_confidence`) in `src/generator.py`
- Stratified random sampler on `PASS` verdicts + 95% upper residual risk bound using Rule of Three (`k == 0`) or exact Clopper-Pearson (`k > 0`), plus bootstrap 95% CI precision/recall (`src/sampler.py`)
