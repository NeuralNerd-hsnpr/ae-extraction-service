"""LLM client interface and the Claude implementation.

Application code depends on `LLMClient`, so tests use a fake and never call a
real model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, cast

import anthropic
from anthropic.types import MessageParam, TextBlockParam, ToolParam

from ae_service.config import Settings

TOOL_NAME = "record_adverse_events"


@dataclass(frozen=True)
class LLMResponse:
    tool_input: dict[str, Any] | None  # None if the model did not call the tool
    model: str
    input_tokens: int
    output_tokens: int


class LLMClient(Protocol):
    def extract(
        self, *, system: str, messages: list[dict[str, Any]], tool_schema: dict[str, Any]
    ) -> LLMResponse: ...


class ClaudeClient:
    """Claude through the Anthropic SDK. Works with a Foundry endpoint via base_url."""

    def __init__(self, settings: Settings) -> None:
        if settings.anthropic_api_key is None:
            raise ValueError("AE_ANTHROPIC_API_KEY is not set")
        self._settings = settings
        self._client = anthropic.Anthropic(
            api_key=settings.anthropic_api_key.get_secret_value(),
            base_url=settings.anthropic_base_url,
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_sdk_max_retries,  # connection errors, 429 and 5xx only
        )

    def extract(
        self, *, system: str, messages: list[dict[str, Any]], tool_schema: dict[str, Any]
    ) -> LLMResponse:
        system_blocks: list[TextBlockParam] = [
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
        ]
        tool: ToolParam = {
            "name": TOOL_NAME,
            "description": "Record the adverse events found in the note.",
            "input_schema": tool_schema,
        }
        response = self._client.messages.create(
            model=self._settings.model,
            max_tokens=self._settings.max_output_tokens,
            system=system_blocks,
            # Messages are built by our own extractor in the SDK's documented shape.
            messages=cast(list[MessageParam], messages),
            tools=[tool],
            tool_choice={"type": "tool", "name": TOOL_NAME},
        )
        tool_input: dict[str, Any] | None = None
        for block in response.content:
            if block.type == "tool_use" and block.name == TOOL_NAME:
                tool_input = dict(block.input)
        return LLMResponse(
            tool_input=tool_input,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
