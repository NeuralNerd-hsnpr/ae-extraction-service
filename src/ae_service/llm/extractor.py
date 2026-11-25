"""Calls the LLM and turns its answer into a validated Pydantic object.

Raw model text never leaves this module. If the output does not parse, the
model gets the exact validation error and tries again, up to a fixed limit.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

from pydantic import BaseModel, ValidationError

from ae_service.llm.client import LLMClient
from ae_service.models import OUTPUT_SCHEMA_VERSION, ExtractionOutput

log = logging.getLogger(__name__)


class ExtractionFailedError(Exception):
    """The model did not produce valid output within the allowed attempts."""

    def __init__(self, message: str, *, provenance: dict[str, Any]) -> None:
        super().__init__(message)
        self.provenance = provenance


@dataclass
class ExtractionAttempts:
    output: ExtractionOutput
    model: str
    model_requested: str
    provider: str
    sdk_version: str
    output_schema_version: str
    attempt_models: list[str]  # model returned on each attempt, in order
    attempts: int
    input_tokens: int = 0
    output_tokens: int = 0
    errors: list[str] = field(default_factory=list)


def schema_fingerprint(model: type[BaseModel]) -> str:
    """Short hash of a model's JSON schema.

    Used only by a golden test to detect contract changes. The stored version is
    the explicit OUTPUT_SCHEMA_VERSION, because this hash can also change on a
    Pydantic upgrade or a description edit.
    """
    canonical = json.dumps(model.model_json_schema(), sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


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
) -> ExtractionAttempts:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    system = load_prompt(prompt_version)
    schema = ExtractionOutput.model_json_schema()
    attempt_models: list[str] = []
    messages: list[dict[str, Any]] = [_note_message(note_text)]
    errors: list[str] = []
    in_tokens = out_tokens = 0
    model = ""

    for attempt in range(1, max_attempts + 1):
        response = client.extract(system=system, messages=messages, tool_schema=schema)
        model = response.model
        attempt_models.append(response.model)
        in_tokens += response.input_tokens
        out_tokens += response.output_tokens
        log.info(
            "llm_call",
            extra={
                "run_id": run_id,
                "attempt": attempt,
                "provider": response.provider,
                "model": response.model,
                "sdk_version": response.sdk_version,
                "prompt_version": prompt_version,
                "model_requested": response.model_requested,
                "output_schema_version": OUTPUT_SCHEMA_VERSION,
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
                    model_requested=response.model_requested,
                    provider=response.provider,
                    sdk_version=response.sdk_version,
                    output_schema_version=OUTPUT_SCHEMA_VERSION,
                    attempt_models=attempt_models,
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

    raise ExtractionFailedError(
        f"No valid output after {max_attempts} attempts: {errors}",
        provenance={
            "provider": response.provider,
            "model_requested": response.model_requested,
            "sdk_version": response.sdk_version,
            "output_schema_version": OUTPUT_SCHEMA_VERSION,
            "attempt_models": attempt_models,
        },
    )
