"""HTTP API.

No `from __future__ import annotations` here: FastAPI must resolve the
Annotated dependency types at runtime.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from psycopg_pool import ConnectionPool

from ae_service.config import Settings
from ae_service.llm.client import ClaudeClient, LLMClient
from ae_service.llm.extractor import ExtractionFailedError
from ae_service.models import ExtractionRequest, ExtractionResult
from ae_service.repository import (
    IdempotencyConflictError,
    InProgressError,
    LeaseLostError,
    Repository,
)
from ae_service.service import ExtractionService

IdempotencyKey = Annotated[str, Header(alias="Idempotency-Key", min_length=8, max_length=128)]
Actor = Annotated[str, Header(alias="X-Actor", min_length=1, max_length=100)]


def create_app(settings: Settings | None = None, llm: LLMClient | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = settings or Settings()  # type: ignore[call-arg]  # read from env
        pool = ConnectionPool(cfg.database_url, min_size=1, max_size=10, open=True)
        app.state.service = ExtractionService(Repository(pool), llm or ClaudeClient(cfg), cfg)
        app.state.repo = Repository(pool)
        try:
            yield
        finally:
            pool.close()

    app = FastAPI(title="AE extraction service", lifespan=lifespan)

    def get_service(request: Request) -> ExtractionService:
        service: ExtractionService = request.app.state.service
        return service

    def get_repo(request: Request) -> Repository:
        repo: Repository = request.app.state.repo
        return repo

    @app.post("/v1/extractions")
    def create_extraction(
        body: ExtractionRequest,
        key: IdempotencyKey,
        actor: Actor,
        service: Annotated[ExtractionService, Depends(get_service)],
    ) -> ExtractionResult:
        try:
            return service.process(body, key=key, actor=actor)
        except IdempotencyConflictError as exc:
            raise HTTPException(409, "Idempotency-Key was used with a different body") from exc
        except (InProgressError, LeaseLostError) as exc:
            raise HTTPException(409, "This request is already being processed") from exc
        except ExtractionFailedError as exc:
            raise HTTPException(502, "The model did not return valid output") from exc

    @app.get("/v1/extractions/{extraction_id}")
    def get_extraction(
        extraction_id: int, repo: Annotated[Repository, Depends(get_repo)]
    ) -> ExtractionResult:
        result = repo.get(extraction_id)
        if result is None:
            raise HTTPException(404, "Not found")
        return result

    return app
