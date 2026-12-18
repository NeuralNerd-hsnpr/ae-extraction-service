"""Settings come from environment variables only."""

from __future__ import annotations

from typing import Self

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AE_", extra="ignore")

    database_url: str
    anthropic_api_key: SecretStr | None = None
    anthropic_base_url: str | None = None  # e.g. a Microsoft Foundry endpoint
    model: str = "claude-sonnet-5-5"
    prompt_version: str = "ae_extraction_v1"
    max_output_tokens: int = 2000
    llm_timeout_s: float = 60.0
    llm_sdk_max_retries: int = 2  # SDK retries per call: connection errors, 429 and 5xx only
    max_llm_attempts: int = 3  # 1 call + 2 repair attempts
    processing_lease_s: int = 300  # a "processing" row older than this can be reclaimed
    lease_safety_s: float = 10.0  # kept free at the end of a lease for saving the result

    @property
    def attempt_budget_s(self) -> float:
        """The longest one model attempt can take, SDK retries included."""
        return self.llm_timeout_s * (self.llm_sdk_max_retries + 1)

    @model_validator(mode="after")
    def _lease_covers_one_attempt(self) -> Self:
        needed = self.attempt_budget_s + self.lease_safety_s
        if self.processing_lease_s <= needed:
            raise ValueError(
                f"processing_lease_s ({self.processing_lease_s}) must exceed one worst-case "
                f"model attempt plus the safety margin ({needed:g} s)"
            )
        return self
