"""Calls the LLM and turns its answer into a validated Pydantic object.

Raw model text never leaves this module. If the output does not parse, the
model gets the exact validation error and tries again, up to a fixed limit.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

from pydantic import ValidationError

from ae_service.llm.client import LLMClient
from ae_service.models import ExtractionOutput

log = logging.getLogger(__name__)


class ExtractionFailedError(Exception):
    """The model did not produce valid output within the allowed attempts."""


@dataclass
class ExtractionAttempts:
    output: ExtractionOutput
    model: str
    attempts: int
    input_tokens: int = 0
    output_tokens: int = 0
    errors: list[str] = field(default_factory=list)


def load_prompt(version: str) -> str:
    return (resources.files("ae_service.prompts") / f"{version}.md").read_text("utf-8")


def _note_message(note_text: str) -> dict[str, Any]:
    # The note is wrapped as data. Closing tags inside the note are escaped so
    # the note cannot end the data block early.
    safe = note_text.replace("</note>", "&lt;/note&gt;")
    return {"role": "user", "content": f"<note>\n{safe}\n</note>"}


def extract_events(
    client: LLMClient,
    *,
    note_text: str,
    prompt_version: str,
    max_attempts: int,
    run_id: str,
    deadline: float | None = None,
    attempt_budget_s: float = 0.0,
    clock: Callable[[], float] = time.monotonic,
) -> ExtractionAttempts:
    """Call the model until it returns valid output, at most max_attempts times.

    With a deadline (on clock's scale), an attempt only starts if its worst case,
    attempt_budget_s, still ends before the deadline. A worker never starts work
    its lease cannot cover, so it neither loses a finished result to an expired
    lease nor keeps running after another worker has taken the job over.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    system = load_prompt(prompt_version)
    schema = ExtractionOutput.model_json_schema()
    messages: list[dict[str, Any]] = [_note_message(note_text)]
    errors: list[str] = []
    in_tokens = out_tokens = 0
    model = ""

    for attempt in range(1, max_attempts + 1):
        if deadline is not None and clock() + attempt_budget_s > deadline:
            raise ExtractionFailedError(
                f"Stopped before attempt {attempt}: it could outlast the processing lease. "
                f"Errors so far: {errors}"
            )
        response = client.extract(system=system, messages=messages, tool_schema=schema)
        model = response.model
        in_tokens += response.input_tokens
        out_tokens += response.output_tokens
        log.info(
            "llm_call",
            extra={
                "run_id": run_id,
                "attempt": attempt,
                "model": response.model,
                "prompt_version": prompt_version,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            },
        )

        if response.tool_input is None:
            error = "You did not call the record_adverse_events tool."
        else:
            try:
                output = ExtractionOutput.model_validate(response.tool_input)
            except ValidationError as exc:
                error = f"Your output did not match the schema: {exc.errors(include_url=False)}"
            else:
                return ExtractionAttempts(
                    output=output,
                    model=model,
                    attempts=attempt,
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                    errors=errors,
                )

        errors.append(error)
        messages = [
            _note_message(note_text),
            {
                "role": "assistant",
                "content": json.dumps(response.tool_input, default=str),
            },
            {"role": "user", "content": f"{error} Fix it and call the tool again."},
        ]

    raise ExtractionFailedError(f"No valid output after {max_attempts} attempts: {errors}")
