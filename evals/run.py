"""Evaluation harness: scores the extraction pipeline against reference cases.

Default mode replays the recorded model answer stored in each case, so the
score is deterministic and runs in CI without an API key. `--live` calls the
real model `--repeats` times and reports the mean and standard deviation.

Usage:
    python -m evals.run --suite reference
    python -m evals.run --suite reference --live --repeats 5
    python -m evals.run --suite reference --write-baseline   # after human approval
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ae_service.core.validation import validate_extraction
from ae_service.llm.client import LLMClient, LLMResponse
from ae_service.llm.extractor import ExtractionFailedError, extract_events

ROOT = Path(__file__).parent
FIELDS = ("severity", "serious", "outcome", "end_date")


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    expected_status: str
    status: str
    expected_events: list[dict[str, Any]]
    events: list[dict[str, Any]]


class ReplayClient:
    """Returns the answer recorded in the case. Deterministic."""

    def __init__(self, tool_input: dict[str, Any]) -> None:
        self._tool_input = tool_input

    def extract(
        self, *, system: str, messages: list[dict[str, Any]], tool_schema: dict[str, Any]
    ) -> LLMResponse:
        return LLMResponse(
            tool_input=self._tool_input,
            model="replay",
            model_requested="replay",
            input_tokens=0,
            output_tokens=0,
            provider="replay",
            sdk_version="replay",
        )


def run_case(case: dict[str, Any], client: LLMClient, prompt_version: str) -> CaseResult:
    try:
        attempts = extract_events(
            client,
            note_text=case["note"],
            prompt_version=prompt_version,
            max_attempts=3,
            run_id=f"eval-{case['id']}",
        )
    except ExtractionFailedError:
        return CaseResult(
            case["id"], case["expected_status"], "failed", case["expected_events"], []
        )

    issues = validate_extraction(
        attempts.output,
        note_text=case["note"],
        report_date=dt.date.fromisoformat(case["report_date"]),
        known_subjects=frozenset(case["known_subjects"]),
    )
    return CaseResult(
        case_id=case["id"],
        expected_status=case["expected_status"],
        status="needs_review" if issues else "accepted",
        expected_events=case["expected_events"],
        events=[e.model_dump(mode="json") for e in attempts.output.events],
    )


def _key(event: dict[str, Any]) -> tuple[str, str]:
    return (" ".join(event["verbatim_term"].split()).casefold(), event["start_date"])


def score(results: list[CaseResult]) -> dict[str, float]:
    """Pure function: results in, metrics out. Unit-tested in tests/unit."""
    need_review = [r for r in results if r.expected_status == "needs_review"]
    good = [r for r in results if r.expected_status == "accepted"]

    expected_total = matched = 0
    fields_total = fields_ok = 0
    for r in results:
        produced = {_key(e): e for e in r.events}
        for exp in r.expected_events:
            expected_total += 1
            got = produced.get(_key(exp))
            if got is None:
                continue
            matched += 1
            for f in FIELDS:
                fields_total += 1
                fields_ok += got.get(f) == exp.get(f)

    def ratio(a: int, b: int, empty: float) -> float:
        return a / b if b else empty

    return {
        "false_accept_rate": ratio(
            sum(r.status == "accepted" for r in need_review), len(need_review), 0.0
        ),
        "review_recall": ratio(
            sum(r.status != "accepted" for r in need_review), len(need_review), 1.0
        ),
        "event_recall": ratio(matched, expected_total, 1.0),
        "field_accuracy": ratio(fields_ok, fields_total, 1.0),
        "accept_rate_on_good": ratio(sum(r.status == "accepted" for r in good), len(good), 1.0),
    }


def check(
    metrics: dict[str, float],
    thresholds: dict[str, Any],
    baseline: dict[str, float] | None,
) -> list[str]:
    """Return failure messages. Empty list means the gate passes."""
    failures: list[str] = []
    for name, rule in thresholds["metrics"].items():
        value = metrics[name]
        if "min" in rule and value < rule["min"]:
            failures.append(f"{name}={value:.3f} is below min {rule['min']}")
        if "max" in rule and value > rule["max"]:
            failures.append(f"{name}={value:.3f} is above max {rule['max']}")
        if rule.get("critical") and baseline is not None and name in baseline:
            worse = value > baseline[name] if "max" in rule else value < baseline[name]
            if worse:
                failures.append(
                    f"CRITICAL {name} regressed: {baseline[name]:.3f} -> {value:.3f} "
                    "(blocked until a human reviews it)"
                )
    return failures


def load_cases(suite: str) -> list[dict[str, Any]]:
    path = ROOT / suite / "cases.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="reference")
    parser.add_argument("--prompt-version", default="ae_extraction_v1")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args(argv)

    cases = load_cases(args.suite)
    thresholds = yaml.safe_load((ROOT / "thresholds.yaml").read_text("utf-8"))
    baseline_path = ROOT / "baseline.json"
    baseline = json.loads(baseline_path.read_text("utf-8")) if baseline_path.exists() else None

    runs: list[dict[str, float]] = []
    for _ in range(args.repeats if args.live else 1):
        results = []
        for case in cases:
            client: LLMClient
            if args.live:
                from ae_service.config import Settings
                from ae_service.llm.client import ClaudeClient

                client = ClaudeClient(Settings(database_url="unused"))
            else:
                client = ReplayClient(case["response"])
            results.append(run_case(case, client, args.prompt_version))
        runs.append(score(results))

    metrics = {k: statistics.mean(r[k] for r in runs) for k in runs[0]}
    print(f"dataset={thresholds['dataset_version']} cases={len(cases)} runs={len(runs)}")
    print(f"{'metric':<22}{'value':>8}{'stdev':>8}{'baseline':>10}")
    for name, value in metrics.items():
        sd = statistics.stdev(r[name] for r in runs) if len(runs) > 1 else 0.0
        base = f"{baseline[name]:.3f}" if baseline and name in baseline else "-"
        print(f"{name:<22}{value:>8.3f}{sd:>8.3f}{base:>10}")

    failures = check(metrics, thresholds, baseline)
    for f in failures:
        print(f"FAIL: {f}")
    if args.write_baseline and not failures:
        baseline_path.write_text(json.dumps(metrics, indent=2) + "\n", "utf-8")
        print(f"baseline written to {baseline_path}")
    print("EVAL GATE:", "FAILED" if failures else "PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
