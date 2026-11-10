"""Punto de entrada FastAPI (patron app-factory para facilitar los tests)."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.api.body_limit import MULTIPART_OVERHEAD_BYTES, BodySizeLimitMiddleware
from app.api.routes import router
from app.config import Settings, get_settings
from app.core.rag import build_rag_service
from app.logging_conf import configure_logging


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.rag = build_rag_service(settings)
        yield

    app = FastAPI(
        title="RAG Asistente Empresarial",
        description="Asistente de conocimiento interno con RAG (retrieval-augmented generation).",
        version=__version__,
        lifespan=lifespan,
    )
    app.include_router(router)
    app.add_middleware(
        BodySizeLimitMiddleware,
        path_limits={
            "/ingest": settings.max_upload_mb * 1024 * 1024 + MULTIPART_OVERHEAD_BYTES,
        },
    )
    return app


app = create_app()
