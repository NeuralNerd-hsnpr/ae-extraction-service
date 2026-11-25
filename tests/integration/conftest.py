"""Integration fixtures: a real PostgreSQL, a fresh database per test.

Needs AE_TEST_ADMIN_URL, e.g. postgresql://postgres@localhost:5432/postgres
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool

from ae_service.api import create_app
from ae_service.config import Settings
from ae_service.migrate import migrate
from ae_service.repository import Repository
from tests.fakes import FakeLLM

MIGRATIONS = Path(__file__).parents[2] / "migrations"
TEMPLATE = "ae_template"


def _admin_url() -> str:
    url = os.environ.get("AE_TEST_ADMIN_URL")
    if not url:
        pytest.fail("AE_TEST_ADMIN_URL is not set; integration tests need a real Postgres")
    return url


def _db_url(admin_url: str, name: str) -> str:
    return admin_url.rsplit("/", 1)[0] + f"/{name}"


@pytest.fixture(scope="session")
def template_db() -> str:
    admin = _admin_url()
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {TEMPLATE}")
        conn.execute(f"CREATE DATABASE {TEMPLATE}")
    url = _db_url(admin, TEMPLATE)
    migrate(url, MIGRATIONS)
    with psycopg.connect(url) as conn:
        conn.execute(
            "INSERT INTO subjects (study_id, subject_id) VALUES "
            "('STUDY-A', 'S-1001'), ('STUDY-A', 'S-1002')"
        )
    return TEMPLATE


@pytest.fixture
def db_url(template_db: str) -> Iterator[str]:
    admin = _admin_url()
    name = f"ae_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f"CREATE DATABASE {name} TEMPLATE {template_db}")
    try:
        yield _db_url(admin, name)
    finally:
        with psycopg.connect(admin, autocommit=True) as conn:
            conn.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


@pytest.fixture
def settings(db_url: str) -> Settings:
    return Settings(database_url=db_url, processing_lease_s=300)


@pytest.fixture
def pool(db_url: str) -> Iterator[ConnectionPool]:
    p = ConnectionPool(db_url, min_size=1, max_size=5, open=True)
    yield p
    p.close()


@pytest.fixture
def repo(pool: ConnectionPool) -> Repository:
    return Repository(pool)


def make_client(settings: Settings, llm: FakeLLM) -> TestClient:
    return TestClient(create_app(settings, llm))
