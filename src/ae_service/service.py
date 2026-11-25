"""Orchestrates one extraction: claim → LLM → validation gate → store.

The LLM call happens outside any database transaction, so a slow model never
holds a lock. Results are written in one transaction, so a crash leaves either
nothing or everything.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from ae_service.config import Settings
from ae_service.core.validation import validate_extraction
from ae_service.llm.client import LLMClient
from ae_service.llm.extractor import ExtractionFailedError, extract_events
from ae_service.models import ExtractionRequest, ExtractionResult
from ae_service.repository import AlreadyDone, Repository

log = logging.getLogger(__name__)


def request_hash(request: ExtractionRequest) -> str:
    canonical = json.dumps(request.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


class ExtractionService:
    def __init__(self, repo: Repository, llm: LLMClient, settings: Settings) -> None:
        self._repo = repo
        self._llm = llm
        self._settings = settings

    def process(self, request: ExtractionRequest, *, key: str, actor: str) -> ExtractionResult:
        claim = self._repo.claim(
            key=key,
            request_hash=request_hash(request),
            study_id=request.study_id,
            actor=actor,
            lease_s=self._settings.processing_lease_s,
        )
        if isinstance(claim, AlreadyDone):
            return self._load(claim.extraction_id)

        try:
            result = extract_events(
                self._llm,
                note_text=request.note_text,
                prompt_version=self._settings.prompt_version,
                max_attempts=self._settings.max_llm_attempts,
                run_id=f"extraction-{claim.extraction_id}",
            )
        except Exception as exc:
            # Record the failure so the same key can be retried, then re-raise.
            # If the model answered at least once, keep what served the calls.
            provenance: dict[str, Any] = {"prompt_version": self._settings.prompt_version}
            if isinstance(exc, ExtractionFailedError):
                provenance.update(exc.provenance)
            self._repo.mark_failed(
                claim,
                actor=actor,
                error=f"{type(exc).__name__}: {exc}",
                provenance=provenance,
            )
            raise

        issues = validate_extraction(
            result.output,
            note_text=request.note_text,
            report_date=request.report_date,
            known_subjects=self._repo.known_subjects(request.study_id),
        )
        self._repo.complete(
            claim,
            actor=actor,
            subject_id=result.output.subject_id,
            events=result.output.events,
            issues=issues,
            model=result.model,
            model_requested=result.model_requested,
            provider=result.provider,
            sdk_version=result.sdk_version,
            output_schema_version=result.output_schema_version,
            attempt_models=result.attempt_models,
            prompt_version=self._settings.prompt_version,
            llm_attempts=result.attempts,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
        )
        return self._load(claim.extraction_id)

    def _load(self, extraction_id: int) -> ExtractionResult:
        result = self._repo.get(extraction_id)
        if result is None:  # pragma: no cover - we just wrote or found it
            raise RuntimeError(f"extraction {extraction_id} not found")
        return result
