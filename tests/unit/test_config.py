import pytest
from pydantic import ValidationError

from ae_service.config import Settings


def test_lease_must_outlast_one_worst_case_model_attempt():
    # One attempt can take llm_timeout_s x (llm_sdk_max_retries + 1) = 60 x 3 = 180 s.
    with pytest.raises(ValidationError, match="processing_lease_s"):
        Settings(database_url="postgresql://unused", processing_lease_s=150, llm_timeout_s=60)


def test_default_settings_leave_room_for_one_attempt():
    s = Settings(database_url="postgresql://unused")
    assert s.processing_lease_s > s.llm_timeout_s * (s.llm_sdk_max_retries + 1)
