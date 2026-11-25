"""Deterministic validation gate for LLM output.

The LLM suggests. This module decides. It has no I/O, so every rule can be
tested exactly.
"""

from __future__ import annotations

import datetime as dt
import re

from ae_service.models import ExtractionOutput, Outcome, ValidationIssue

_WS = re.compile(r"\s+")


def _normalise(text: str) -> str:
    return _WS.sub(" ", text).strip().casefold()


def validate_extraction(
    output: ExtractionOutput,
    *,
    note_text: str,
    report_date: dt.date,
    known_subjects: frozenset[str],
) -> list[ValidationIssue]:
    """Return every rule the output breaks. An empty list means it passed."""
    issues: list[ValidationIssue] = []

    if output.subject_id not in known_subjects:
        issues.append(
            ValidationIssue(
                rule="subject_exists",
                message=f"Subject {output.subject_id!r} is not enrolled in this study.",
            )
        )

    if output.subject_id not in note_text:
        issues.append(
            ValidationIssue(
                rule="subject_in_source",
                message="Subject ID does not appear in the note.",
            )
        )

    source = _normalise(note_text)
    seen: set[tuple[str, dt.date]] = set()

    for i, event in enumerate(output.events):
        if _normalise(event.verbatim_term) not in source:
            issues.append(
                ValidationIssue(
                    rule="term_in_source",
                    message=f"Term {event.verbatim_term!r} is not in the note text.",
                    event_index=i,
                )
            )

        if event.start_date > report_date:
            issues.append(
                ValidationIssue(
                    rule="start_not_after_report",
                    message="Start date is after the report date.",
                    event_index=i,
                )
            )

        if event.end_date is not None:
            if event.end_date < event.start_date:
                issues.append(
                    ValidationIssue(
                        rule="end_not_before_start",
                        message="End date is before start date.",
                        event_index=i,
                    )
                )
            if event.end_date > report_date:
                issues.append(
                    ValidationIssue(
                        rule="end_not_after_report",
                        message="End date is after the report date.",
                        event_index=i,
                    )
                )

        if event.serious and event.outcome is None:
            issues.append(
                ValidationIssue(
                    rule="serious_needs_outcome",
                    message="A serious event must have an outcome.",
                    event_index=i,
                )
            )

        if event.outcome is Outcome.FATAL and not event.serious:
            issues.append(
                ValidationIssue(
                    rule="fatal_is_serious",
                    message="A fatal outcome must be marked serious.",
                    event_index=i,
                )
            )

        key = (_normalise(event.verbatim_term), event.start_date)
        if key in seen:
            issues.append(
                ValidationIssue(
                    rule="no_duplicate_events",
                    message="The same term and start date appear twice.",
                    event_index=i,
                )
            )
        seen.add(key)

    return issues
