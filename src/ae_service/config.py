"""Settings come from environment variables only."""

from __future__ import annotations

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AE_", extra="ignore")

    database_url: str
    anthropic_api_key: SecretStr | None = None
    anthropic_base_url: str | None = None  # e.g. a Microsoft Foundry endpoint
    # Recorded with every call. Set it to match the endpoint, e.g. "azure-foundry".
    llm_provider: str = "anthropic"
    model: str = "claude-sonnet-5-5"
    prompt_version: str = "ae_extraction_v1"
    max_output_tokens: int = 2000
    llm_timeout_s: float = 60.0
    max_llm_attempts: int = 3  # 1 call + 2 repair attempts
    processing_lease_s: int = 300  # a "processing" row older than this can be reclaimed
