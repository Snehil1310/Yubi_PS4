# Voice Agent Compliance Audit System (Phase 1)

Offline, deterministic compliance audit pipeline for AI finance collections voice agents.

## Quickstart

```bash
pip install -r requirements.txt
make run
```

Or via Docker (with network disabled at runtime):

```bash
docker build -t voice-agent-audit .
docker run --rm --network none voice-agent-audit
```

## Oracle vs. Tier 0 Monitors

`src/monitors/oracle.py` and `src/monitors/tier0.py` share rule patterns and thresholds loaded from `src/policies/policy.yaml` (`CompiledPolicy`), share no detection code, and differ in evaluation logic: `tier0.py` implements incremental single-pass state machines, whereas `oracle.py` implements independent brute-force sequence-slicing checks.
