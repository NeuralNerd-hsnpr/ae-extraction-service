"""Test doubles. No test in this repo calls a real model."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from ae_service.llm.client import LLMResponse

FIXTURES = Path(__file__).parent / "fixtures" / "llm"
# What the fake client "sent". Recorded fixtures return "claude-sonnet-5-5",
# so requested and returned always differ in tests and a swap is caught.
REQUESTED_ALIAS = "claude-sonnet-5"


def recorded(name: str) -> LLMResponse:
    """Load a recorded model response from tests/fixtures/llm/<name>.json."""
    data = json.loads((FIXTURES / f"{name}.json").read_text("utf-8"))
    return LLMResponse(
        tool_input=data["tool_input"],
        model=data["model"],
        input_tokens=data["input_tokens"],
        output_tokens=data["output_tokens"],
        model_requested=REQUESTED_ALIAS,
        provider="fake",
        sdk_version="test-sdk",
    )


class FakeLLM:
    """Returns queued responses in order and records every call."""

    def __init__(self, *responses: LLMResponse | Exception) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.release = threading.Event()
        self.release.set()  # set = do not block
        self.entered = threading.Event()

    def extract(
        self, *, system: str, messages: list[dict[str, Any]], tool_schema: dict[str, Any]
    ) -> LLMResponse:
        self.calls.append({"system": system, "messages": messages, "tool_schema": tool_schema})
        self.entered.set()
        if not self.release.wait(timeout=10):
            raise TimeoutError("FakeLLM was never released")
        if not self._responses:
            raise AssertionError("FakeLLM called more times than expected")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
