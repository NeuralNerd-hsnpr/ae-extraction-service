"""PostgreSQL access. Every group of related writes runs in one transaction."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from ae_service.models import (
    AdverseEvent,
    ExtractionResult,
    ExtractionStatus,
    ValidationIssue,
)


class IdempotencyConflictError(Exception):
    """Same idempotency key, different request body."""


class InProgressError(Exception):
    """Another worker is processing this key and its lease has not expired."""


class LeaseLostError(Exception):
    """This worker's claim was taken over by another worker. Nothing was written."""


@dataclass(frozen=True)
class Claim:
    extraction_id: int
    token: uuid.UUID


@dataclass(frozen=True)
class AlreadyDone:
    extraction_id: int


class Repository:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def claim(
        self, *, key: str, request_hash: str, study_id: str, actor: str, lease_s: int
    ) -> Claim | AlreadyDone:
        """Create or take over the extraction for this key, atomically."""
        token = uuid.uuid4()
        with self._pool.connection() as conn, conn.transaction():
            row = conn.execute(
                """
                INSERT INTO extractions
                    (idempotency_key, request_hash, study_id, status, claim_token)
                VALUES (%s, %s, %s, 'processing', %s)
                ON CONFLICT (idempotency_key) DO NOTHING
                RETURNING id
                """,
                (key, request_hash, study_id, token),
            ).fetchone()
            if row is not None:
                self._audit(conn, row[0], "received", actor, {"study_id": study_id})
                return Claim(row[0], token)

            existing = conn.execute(
                """
                SELECT id, request_hash, status,
                       updated_at < now() - make_interval(secs => %s) AS lease_expired
                FROM extractions WHERE idempotency_key = %s
                FOR UPDATE
                """,
                (lease_s, key),
            ).fetchone()
            if existing is None:  # pragma: no cover - the row exists, we just conflicted on it
                raise RuntimeError("idempotency row vanished")
            extraction_id, stored_hash, status, lease_expired = existing

            if stored_hash != request_hash:
                raise IdempotencyConflictError(key)
            if status in (ExtractionStatus.ACCEPTED, ExtractionStatus.NEEDS_REVIEW):
                return AlreadyDone(extraction_id)
            if status == ExtractionStatus.PROCESSING and not lease_expired:
                raise InProgressError(key)

            # Failed, or processing with an expired lease: take it over.
            conn.execute(
                """
                UPDATE extractions
                SET status = 'processing', claim_token = %s, error = NULL, updated_at = now()
                WHERE id = %s
                """,
                (token, extraction_id),
            )
            self._audit(conn, extraction_id, "reclaimed", actor, {"previous_status": status})
            return Claim(extraction_id, token)

    def known_subjects(self, study_id: str) -> frozenset[str]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT subject_id FROM subjects WHERE study_id = %s", (study_id,)
            ).fetchall()
        return frozenset(r[0] for r in rows)

    def complete(
        self,
        claim: Claim,
        *,
        actor: str,
        subject_id: str,
        events: list[AdverseEvent],
        issues: list[ValidationIssue],
        model: str,
        model_requested: str,
        provider: str,
        sdk_version: str,
        output_schema_version: str,
        attempt_models: list[str],
        prompt_version: str,
        llm_attempts: int,
        input_tokens: int,
        output_tokens: int,
    ) -> ExtractionStatus:
        status = ExtractionStatus.NEEDS_REVIEW if issues else ExtractionStatus.ACCEPTED
        with self._pool.connection() as conn, conn.transaction():
            updated = conn.execute(
                """
                UPDATE extractions
                SET status = %s, subject_id = %s, issues = %s, model = %s,
                    model_requested = %s, provider = %s, sdk_version = %s,
                    output_schema_version = %s,
                    prompt_version = %s, llm_attempts = %s, input_tokens = %s,
                    output_tokens = %s, claim_token = NULL, updated_at = now()
                WHERE id = %s AND status = 'processing' AND claim_token = %s
                """,
                (
                    status.value,
                    subject_id,
                    Jsonb([i.model_dump() for i in issues]),
                    model,
                    model_requested,
                    provider,
                    sdk_version,
                    output_schema_version,
                    prompt_version,
                    llm_attempts,
                    input_tokens,
                    output_tokens,
                    claim.extraction_id,
                    claim.token,
                ),
            ).rowcount
            if updated != 1:
                raise LeaseLostError(str(claim.extraction_id))

            for index, event in enumerate(events):
                conn.execute(
                    """
                    INSERT INTO adverse_events
                        (extraction_id, event_index, verbatim_term, start_date, end_date,
                         severity, serious, outcome)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        claim.extraction_id,
                        index,
                        event.verbatim_term,
                        event.start_date,
                        event.end_date,
                        event.severity.value,
                        event.serious,
                        event.outcome.value if event.outcome else None,
                    ),
                )
            self._audit(
                conn,
                claim.extraction_id,
                "completed",
                actor,
                {
                    "status": status.value,
                    "event_count": len(events),
                    "issue_rules": sorted({i.rule for i in issues}),
                    "provider": provider,
                    "model_requested": model_requested,
                    "model": model,
                    "sdk_version": sdk_version,
                    "output_schema_version": output_schema_version,
                    "attempt_models": attempt_models,
                    "prompt_version": prompt_version,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                },
            )
        return status

    def mark_failed(
        self, claim: Claim, *, actor: str, error: str, provenance: dict[str, Any]
    ) -> None:
        with self._pool.connection() as conn, conn.transaction():
            updated = conn.execute(
                """
                UPDATE extractions
                SET status = 'failed', error = %s, claim_token = NULL, updated_at = now()
                WHERE id = %s AND status = 'processing' AND claim_token = %s
                """,
                (error[:2000], claim.extraction_id, claim.token),
            ).rowcount
            if updated == 1:
                self._audit(
                    conn,
                    claim.extraction_id,
                    "failed",
                    actor,
                    # error last, so a provenance key can never overwrite it
                    {**provenance, "error": error[:500]},
                )

    def get(self, extraction_id: int) -> ExtractionResult | None:
        # A dict cursor, not conn.row_factory: pooled connections are shared.
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute(
                "SELECT * FROM extractions WHERE id = %s", (extraction_id,)
            ).fetchone()
            if row is None:
                return None
            events = cur.execute(
                """
                SELECT verbatim_term, start_date, end_date, severity, serious, outcome
                FROM adverse_events WHERE extraction_id = %s ORDER BY event_index
                """,
                (extraction_id,),
            ).fetchall()
        return ExtractionResult(
            extraction_id=row["id"],
            status=ExtractionStatus(row["status"]),
            subject_id=row["subject_id"],
            events=[AdverseEvent.model_validate(e) for e in events],
            issues=[ValidationIssue.model_validate(i) for i in row["issues"]],
            model=row["model"],
            prompt_version=row["prompt_version"],
            provider=row["provider"],
            model_requested=row["model_requested"],
            sdk_version=row["sdk_version"],
            output_schema_version=row["output_schema_version"],
        )

    @staticmethod
    def _audit(
        conn: psycopg.Connection[Any],
        extraction_id: int,
        event_type: str,
        actor: str,
        details: dict[str, Any],
    ) -> None:
        conn.execute(
            """
            INSERT INTO audit_events (extraction_id, event_type, actor, details)
            VALUES (%s, %s, %s, %s)
            """,
            (extraction_id, event_type, actor, Jsonb(details)),
        )
