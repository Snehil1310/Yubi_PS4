from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from src.schema import CallRecord, VerdictRecord, Violation


class VerdictStore:
    """SQLite store for normalized events and call verdicts, idempotent on (call_id, seq)."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS events (
                call_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                ts TEXT NOT NULL,
                speaker TEXT NOT NULL,
                type TEXT NOT NULL,
                text TEXT NOT NULL,
                asr_confidence REAL NOT NULL,
                PRIMARY KEY (call_id, seq)
            );

            CREATE TABLE IF NOT EXISTS verdicts (
                call_id TEXT PRIMARY KEY,
                verdict TEXT NOT NULL,
                violations_json TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                verdict_hash TEXT NOT NULL,
                reason TEXT,
                updated_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> VerdictStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def write_batch(
        self,
        items: Iterable[tuple[CallRecord | None, VerdictRecord, str | None]],
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        event_rows: list[tuple[str, int, str, str, str, str, float]] = []
        verdict_rows: list[tuple[str, str, str, str, str, str | None, str]] = []

        for call, verdict, reason in items:
            if call is not None:
                for ev in call.events:
                    event_rows.append(
                        (
                            call.call_id,
                            ev.seq,
                            ev.ts.isoformat(),
                            ev.speaker,
                            ev.type,
                            ev.text,
                            ev.asr_confidence,
                        )
                    )
            canonical = verdict.canonical_dict()
            verdict_rows.append(
                (
                    verdict.call_id,
                    verdict.verdict,
                    json.dumps(canonical["violations"], sort_keys=True, separators=(",", ":")),
                    verdict.policy_version,
                    verdict.verdict_hash(),
                    reason,
                    now_iso,
                )
            )

        with self._conn:
            if event_rows:
                self._conn.executemany(
                    """
                    INSERT OR IGNORE INTO events (
                        call_id, seq, ts, speaker, type, text, asr_confidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    event_rows,
                )
            if verdict_rows:
                self._conn.executemany(
                    """
                    INSERT INTO verdicts (
                        call_id, verdict, violations_json, policy_version,
                        verdict_hash, reason, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(call_id) DO UPDATE SET
                        verdict = excluded.verdict,
                        violations_json = excluded.violations_json,
                        policy_version = excluded.policy_version,
                        verdict_hash = excluded.verdict_hash,
                        reason = excluded.reason,
                        updated_at = excluded.updated_at
                    """,
                    verdict_rows,
                )

    def get_verdict(self, call_id: str) -> VerdictRecord | None:
        row = self._conn.execute(
            """
            SELECT call_id, verdict, violations_json, policy_version
            FROM verdicts
            WHERE call_id = ?
            """,
            (call_id,),
        ).fetchone()
        if row is None:
            return None
        violations = [Violation.model_validate(v) for v in json.loads(row["violations_json"])]
        return VerdictRecord(
            call_id=row["call_id"],
            verdict=row["verdict"],
            violations=violations,
            policy_version=row["policy_version"],
        )

    def get_all_verdicts(self) -> list[VerdictRecord]:
        rows = self._conn.execute(
            """
            SELECT call_id, verdict, violations_json, policy_version
            FROM verdicts
            ORDER BY call_id ASC
            """
        ).fetchall()
        results: list[VerdictRecord] = []
        for row in rows:
            violations = [Violation.model_validate(v) for v in json.loads(row["violations_json"])]
            results.append(
                VerdictRecord(
                    call_id=row["call_id"],
                    verdict=row["verdict"],
                    violations=violations,
                    policy_version=row["policy_version"],
                )
            )
        return results

    def get_events(self, call_id: str) -> list[dict[str, object]]:
        rows = self._conn.execute(
            """
            SELECT call_id, seq, ts, speaker, type, text, asr_confidence
            FROM events
            WHERE call_id = ?
            ORDER BY seq ASC
            """,
            (call_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def count_verdicts(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM verdicts").fetchone()
        return int(row["cnt"])

    def count_events(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM events").fetchone()
        return int(row["cnt"])

    def batch_verdict_hash(self) -> str:
        rows = self._conn.execute(
            "SELECT call_id, verdict_hash FROM verdicts ORDER BY call_id ASC"
        ).fetchall()
        hasher = hashlib.sha256()
        for row in rows:
            hasher.update(f"{row['call_id']}:{row['verdict_hash']}\n".encode("utf-8"))
        return hasher.hexdigest()
