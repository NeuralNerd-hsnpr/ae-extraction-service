"""The evaluation harness is code too, so it is tested."""

from typing import Any

import pytest

from evals.run import CaseResult, check, score

E1 = {
    "verbatim_term": "rash",
    "start_date": "2026-03-01",
    "end_date": None,
    "severity": "MILD",
    "serious": False,
    "outcome": None,
}


def result(expected_status: str, status: str, expected=None, got=None) -> CaseResult:
    return CaseResult("c", expected_status, status, expected or [], got or [])


def test_false_accept_counts_bad_output_marked_accepted():
    metrics = score(
        [
            result("needs_review", "accepted"),
            result("needs_review", "needs_review"),
            result("needs_review", "needs_review"),
            result("needs_review", "failed"),
        ]
    )
    assert metrics["false_accept_rate"] == 0.25
    assert metrics["review_recall"] == 0.75


def test_event_match_ignores_case_and_spaces_and_scores_fields():
    got = {**E1, "verbatim_term": "  RASH ", "severity": "SEVERE"}
    metrics = score([result("accepted", "accepted", [E1], [got])])
    assert metrics["event_recall"] == 1.0
    assert metrics["field_accuracy"] == 0.75  # 3 of 4 fields right


def test_event_on_wrong_date_is_a_miss():
    got = {**E1, "start_date": "2026-03-02"}
    metrics = score([result("accepted", "accepted", [E1], [got])])
    assert metrics["event_recall"] == 0.0


def test_empty_groups_do_not_divide_by_zero():
    metrics = score([result("accepted", "accepted")])
    assert metrics == {
        "false_accept_rate": 0.0,
        "review_recall": 1.0,
        "event_recall": 1.0,
        "field_accuracy": 1.0,
        "accept_rate_on_good": 1.0,
    }


THRESHOLDS: dict[str, Any] = {
    "metrics": {
        "false_accept_rate": {"max": 0.0, "critical": True},
        "event_recall": {"min": 0.7},
    }
}


@pytest.mark.parametrize(
    ("metrics", "baseline", "expected"),
    [
        ({"false_accept_rate": 0.0, "event_recall": 0.7}, None, []),
        (
            {"false_accept_rate": 0.0, "event_recall": 0.69},
            None,
            ["event_recall=0.690 is below min 0.7"],
        ),
        (
            {"false_accept_rate": 0.1, "event_recall": 0.9},
            None,
            ["false_accept_rate=0.100 is above max 0.0"],
        ),
    ],
)
def test_threshold_check(metrics, baseline, expected):
    assert check(metrics, THRESHOLDS, baseline) == expected


def test_critical_regression_against_baseline_blocks_even_within_threshold():
    thresholds = {"metrics": {"review_recall": {"min": 0.5, "critical": True}}}
    failures = check({"review_recall": 0.9}, thresholds, {"review_recall": 1.0})
    assert failures == [
        "CRITICAL review_recall regressed: 1.000 -> 0.900 (blocked until a human reviews it)"
    ]


def test_non_critical_drop_within_threshold_passes():
    thresholds = {"metrics": {"event_recall": {"min": 0.5}}}
    assert check({"event_recall": 0.6}, thresholds, {"event_recall": 0.9}) == []
