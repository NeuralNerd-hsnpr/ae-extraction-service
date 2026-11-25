"""ClaudeClient without network: the SDK's messages.create is replaced by a stub."""

import re
from types import SimpleNamespace
from typing import Any

import anthropic
import pytest
from pydantic import SecretStr

from ae_service.config import Settings
from ae_service.llm.client import TOOL_NAME, ClaudeClient


def settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "database_url": "unused",
        "anthropic_api_key": SecretStr("test-key-not-real"),
        "model": "claude-sonnet-5-5",
    }
    values.update(overrides)
    return Settings(**values)


def fake_message(blocks: list[Any], model: str = "claude-sonnet-5-5-20261001") -> Any:
    return SimpleNamespace(
        content=blocks,
        model=model,
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


def client_with(response: Any, **overrides: Any) -> tuple[ClaudeClient, list[dict[str, Any]]]:
    client = ClaudeClient(settings(**overrides))
    calls: list[dict[str, Any]] = []

    def create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return response

    client._client.messages.create = create  # type: ignore[method-assign]
    return client, calls


def test_records_provider_sdk_and_the_model_the_api_returned():
    tool_block = SimpleNamespace(type="tool_use", name=TOOL_NAME, input={"subject_id": "S-1"})
    client, calls = client_with(fake_message([tool_block]))

    resp = client.extract(system="sys", messages=[{"role": "user", "content": "x"}], tool_schema={})

    assert resp.provider == "anthropic"  # the default
    assert re.fullmatch(r"\d+\.\d+\.\d+.*", resp.sdk_version)
    assert resp.sdk_version == anthropic.__version__
    # Requested an alias, the API answered with a dated model: keep both, and
    # "requested" must be exactly what was sent.
    assert calls[0]["model"] == "claude-sonnet-5-5"
    assert resp.model_requested == "claude-sonnet-5-5"
    assert resp.model == "claude-sonnet-5-5-20261001"
    assert resp.tool_input == {"subject_id": "S-1"}
    assert (resp.input_tokens, resp.output_tokens) == (100, 20)


def test_forces_the_tool_and_caches_the_system_prompt():
    client, calls = client_with(fake_message([]))
    client.extract(system="sys", messages=[], tool_schema={"type": "object"})

    assert calls[0]["tool_choice"] == {"type": "tool", "name": TOOL_NAME}
    assert calls[0]["tools"][0]["input_schema"] == {"type": "object"}
    assert calls[0]["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_no_tool_call_gives_none_not_text():
    text_block = SimpleNamespace(type="text", text="I think there are no events")
    client, _ = client_with(fake_message([text_block]))
    resp = client.extract(system="s", messages=[], tool_schema={})
    assert resp.tool_input is None


def test_provider_comes_from_config_for_other_endpoints():
    client, _ = client_with(
        fake_message([]),
        llm_provider="azure-foundry",
        anthropic_base_url="https://example-foundry.invalid/anthropic",
    )
    resp = client.extract(system="s", messages=[], tool_schema={})
    assert resp.provider == "azure-foundry"


def test_missing_api_key_fails_at_startup():
    with pytest.raises(ValueError, match="AE_ANTHROPIC_API_KEY"):
        ClaudeClient(settings(anthropic_api_key=None))
