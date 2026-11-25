"""Data models used at every boundary: API, LLM output and database rows."""

from __future__ import annotations

import datetime as dt
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Severity(StrEnum):
    """CDISC controlled terminology for AESEV."""

    MILD = "MILD"
    MODERATE = "MODERATE"
    SEVERE = "SEVERE"


class Outcome(StrEnum):
    """CDISC controlled terminology for AEOUT (subset)."""

    RECOVERED = "RECOVERED/RESOLVED"
    RECOVERING = "RECOVERING/RESOLVING"
    NOT_RECOVERED = "NOT RECOVERED/NOT RESOLVED"
    RECOVERED_WITH_SEQUELAE = "RECOVERED/RESOLVED WITH SEQUELAE"
    FATAL = "FATAL"
    UNKNOWN = "UNKNOWN"


class AdverseEvent(BaseModel):
    """One adverse event as proposed by the LLM. Not trusted until validated."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    verbatim_term: str = Field(min_length=1, max_length=200)
    start_date: dt.date
    end_date: dt.date | None = None
    severity: Severity
    serious: bool
    outcome: Outcome | None = None


# Version of the output contract (ExtractionOutput + AdverseEvent). Bump it on
# purpose when the contract changes; tests/unit/test_extractor.py pins the
# schema fingerprint so a change cannot go unnoticed.
OUTPUT_SCHEMA_VERSION = "1"


class ExtractionOutput(BaseModel):
    """The full structured output expected from the LLM."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    subject_id: str = Field(min_length=1, max_length=40)
    events: list[AdverseEvent]


class ExtractionRequest(BaseModel):
    """API input: one clinical note for one study."""

    model_config = ConfigDict(extra="forbid")

    study_id: str = Field(min_length=1, max_length=40)
    note_text: str = Field(min_length=1, max_length=20_000)
    report_date: dt.date


class ValidationIssue(BaseModel):
    """A deterministic rule that the LLM output broke."""

    model_config = ConfigDict(frozen=True)

    rule: str
    message: str
    event_index: int | None = None


class ExtractionStatus(StrEnum):
    PROCESSING = "processing"
    ACCEPTED = "accepted"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


class ExtractionResult(BaseModel):
    """API output."""

    extraction_id: int
    status: ExtractionStatus
    subject_id: str | None
    events: list[AdverseEvent]
    issues: list[ValidationIssue]
    model: str | None  # model id returned by the API
    prompt_version: str | None
    provider: str | None = None
    model_requested: str | None = None
    sdk_version: str | None = None
    output_schema_version: str | None = None
