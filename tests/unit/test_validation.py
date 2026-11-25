import datetime as dt

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ae_service.core.validation import validate_extraction
from ae_service.models import (
    AdverseEvent,
    ExtractionOutput,
    Outcome,
    Severity,
    ValidationIssue,
)

NOTE = (
    "Subject S-1001 reported a Mild  Headache on 2 March, resolved next day. "
    "Admitted with pneumonia on 5 March."
)
REPORT = dt.date(2026, 3, 10)
SUBJECTS = frozenset({"S-1001", "S-1002"})


def event(**overrides: object) -> AdverseEvent:
    base: dict[str, object] = {
        "verbatim_term": "mild headache",
        "start_date": dt.date(2026, 3, 2),
        "end_date": dt.date(2026, 3, 3),
        "severity": Severity.MILD,
        "serious": False,
        "outcome": Outcome.RECOVERED,
    }
    base.update(overrides)
    return AdverseEvent.model_validate(base)


def rules(output: ExtractionOutput, note: str = NOTE) -> list[str]:
    issues = validate_extraction(
        output, note_text=note, report_date=REPORT, known_subjects=SUBJECTS
    )
    return [i.rule for i in issues]


def test_valid_output_has_no_issues():
    output = ExtractionOutput(
        subject_id="S-1001",
        events=[
            event(),
            event(
                verbatim_term="pneumonia",
                start_date=dt.date(2026, 3, 5),
                end_date=None,
                severity=Severity.SEVERE,
                serious=True,
                outcome=Outcome.RECOVERING,
            ),
        ],
    )
    assert rules(output) == []


def test_no_events_is_valid():
    assert rules(ExtractionOutput(subject_id="S-1001", events=[])) == []


def test_term_match_ignores_case_and_extra_spaces():
    # The note says "Mild  Headache" (capitals, two spaces).
    output = ExtractionOutput(subject_id="S-1001", events=[event(verbatim_term="MILD headache")])
    assert rules(output) == []


# Each rule: the exact issue (rule, message the reviewer sees, which event).
@pytest.mark.parametrize(
    ("ev", "expected"),
    [
        (
            event(verbatim_term="migraine"),
            ("term_in_source", "Term 'migraine' is not in the note text."),
        ),
        (
            event(start_date=dt.date(2026, 3, 11), end_date=None),
            ("start_not_after_report", "Start date is after the report date."),
        ),
        (
            event(end_date=dt.date(2026, 3, 1)),
            ("end_not_before_start", "End date is before start date."),
        ),
        (
            event(end_date=dt.date(2026, 3, 11)),
            ("end_not_after_report", "End date is after the report date."),
        ),
        (
            event(serious=True, outcome=None),
            ("serious_needs_outcome", "A serious event must have an outcome."),
        ),
        (
            event(serious=False, outcome=Outcome.FATAL),
            ("fatal_is_serious", "A fatal outcome must be marked serious."),
        ),
    ],
)
def test_each_event_rule_gives_one_exact_issue(ev: AdverseEvent, expected: tuple[str, str]):
    # The bad event is second, after a different valid event, so a wrong or
    # missing event_index is caught and the duplicate rule does not fire.
    valid_first = event(
        verbatim_term="pneumonia",
        start_date=dt.date(2026, 3, 5),
        end_date=None,
        severity=Severity.SEVERE,
        serious=True,
        outcome=Outcome.RECOVERING,
    )
    output = ExtractionOutput(subject_id="S-1001", events=[valid_first, ev])
    assert validate_extraction(
        output, note_text=NOTE, report_date=REPORT, known_subjects=SUBJECTS
    ) == [ValidationIssue(rule=expected[0], message=expected[1], event_index=1)]


def test_issue_points_at_the_right_event():
    output = ExtractionOutput(
        subject_id="S-1001", events=[event(), event(verbatim_term="migraine")]
    )
    issues = validate_extraction(
        output, note_text=NOTE, report_date=REPORT, known_subjects=SUBJECTS
    )
    assert [(i.rule, i.event_index) for i in issues] == [("term_in_source", 1)]


def test_start_on_report_date_is_allowed():
    output = ExtractionOutput(
        subject_id="S-1001", events=[event(start_date=REPORT, end_date=REPORT)]
    )
    assert rules(output) == []


def test_end_equal_to_start_is_allowed():
    output = ExtractionOutput(
        subject_id="S-1001",
        events=[event(start_date=dt.date(2026, 3, 2), end_date=dt.date(2026, 3, 2))],
    )
    assert rules(output) == []


def test_unknown_subject_is_flagged():
    note = NOTE.replace("S-1001", "S-7777")
    output = ExtractionOutput(subject_id="S-7777", events=[event()])
    assert validate_extraction(
        output, note_text=note, report_date=REPORT, known_subjects=SUBJECTS
    ) == [
        ValidationIssue(
            rule="subject_exists",
            message="Subject 'S-7777' is not enrolled in this study.",
            event_index=None,
        )
    ]


def test_subject_not_in_note_is_flagged():
    output = ExtractionOutput(subject_id="S-1002", events=[event()])
    assert validate_extraction(
        output, note_text=NOTE, report_date=REPORT, known_subjects=SUBJECTS
    ) == [
        ValidationIssue(
            rule="subject_in_source",
            message="Subject ID does not appear in the note.",
            event_index=None,
        )
    ]


def test_duplicate_events_are_flagged_once_each():
    output = ExtractionOutput(subject_id="S-1001", events=[event(), event(), event()])
    message = "The same term and start date appear twice."
    assert validate_extraction(
        output, note_text=NOTE, report_date=REPORT, known_subjects=SUBJECTS
    ) == [
        ValidationIssue(rule="no_duplicate_events", message=message, event_index=1),
        ValidationIssue(rule="no_duplicate_events", message=message, event_index=2),
    ]


def test_term_with_trailing_space_at_end_of_note_matches():
    # Models sometimes return "pneumonia " with a trailing space. The note ends
    # with "pneumonia" (no full stop), so only whitespace normalisation matches it.
    note = "Subject S-1001 was admitted with pneumonia"
    output = ExtractionOutput(
        subject_id="S-1001",
        events=[event(verbatim_term="pneumonia ", start_date=dt.date(2026, 3, 5), end_date=None)],
    )
    assert rules(output, note) == []


def test_same_term_on_different_dates_is_not_a_duplicate():
    output = ExtractionOutput(
        subject_id="S-1001",
        events=[event(), event(start_date=dt.date(2026, 3, 4), end_date=None)],
    )
    assert rules(output) == []


# Property: whatever valid dates and terms we pick, the gate must not complain;
# and any end date before the start date must always be caught.
terms = st.sampled_from(["mild headache", "pneumonia", "subject s-1001"])
days = st.integers(min_value=0, max_value=60)
base_day = dt.date(2026, 1, 1)
report_day = base_day + dt.timedelta(days=60)


@given(term=terms, start=days, length=st.integers(min_value=0, max_value=60))
def test_property_valid_events_pass(term: str, start: int, length: int):
    start_date = base_day + dt.timedelta(days=start)
    end_date = min(start_date + dt.timedelta(days=length), report_day)
    output = ExtractionOutput(
        subject_id="S-1001",
        events=[event(verbatim_term=term, start_date=start_date, end_date=end_date)],
    )
    issues = validate_extraction(
        output, note_text=NOTE, report_date=report_day, known_subjects=SUBJECTS
    )
    assert issues == []


@given(start=days, back=st.integers(min_value=1, max_value=30))
def test_property_end_before_start_always_caught(start: int, back: int):
    start_date = base_day + dt.timedelta(days=start)
    output = ExtractionOutput(
        subject_id="S-1001",
        events=[event(start_date=start_date, end_date=start_date - dt.timedelta(days=back))],
    )
    issues = validate_extraction(
        output, note_text=NOTE, report_date=report_day, known_subjects=SUBJECTS
    )
    assert "end_not_before_start" in [i.rule for i in issues]
