"""Endpoints HTTP de la API."""

from __future__ import annotations

import hmac
import logging

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app import __version__
from app.core.llm import LLMResponseError
from app.core.loaders import (
    DocumentParseError,
    UnsupportedFormatError,
    extract_text,
    is_supported,
    unsupported_error,
)
from app.core.rag import RagService
from app.core.vectorstore import VectorStoreError
from app.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    IngestResponse,
    SourceChunk,
    StatsResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _rag(request: Request) -> RagService:
    return request.app.state.rag


def _vector_store_unavailable(exc: VectorStoreError) -> HTTPException:
    # Qdrant caido o que rechaza la operacion: un fallo de una dependencia (503), no un 500
    # con traza. El detalle tecnico va al log, no a la respuesta.
    logger.warning("Fallo del almacen vectorial: %s", exc)
    return HTTPException(status_code=503, detail="El almacen vectorial no esta disponible")


def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    settings = request.app.state.settings
    expected = settings.api_key
    if not expected:
        if settings.environment.lower() in {"prod", "production"}:
            raise HTTPException(
                status_code=503, detail="RAG_API_KEY no configurada en produccion"
            )
        return
    if not x_api_key or not _key_matches(x_api_key, expected):
        raise HTTPException(status_code=401, detail="API key invalida o ausente")


def _key_matches(received: str, expected: str) -> bool:
    # hmac.compare_digest(str, str) lanza TypeError si alguno no es ASCII (500 en
    # vez de 401). Starlette decodifica las cabeceras como latin-1: encode("latin-1")
    # recupera los bytes enviados, que se comparan con la clave en UTF-8.
    try:
        raw = received.encode("latin-1")
    except UnicodeEncodeError:
        return False
    return hmac.compare_digest(raw, expected.encode("utf-8"))


@router.get("/health", response_model=HealthResponse, tags=["sistema"])
def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    return HealthResponse(status="ok", version=__version__, environment=settings.environment)


@router.get(
    "/stats",
    response_model=StatsResponse,
    tags=["sistema"],
    dependencies=[Depends(require_api_key)],
)
def stats(request: Request) -> StatsResponse:
    settings = request.app.state.settings
    try:
        chunks_total = _rag(request).store.count()
    except VectorStoreError as exc:
        raise _vector_store_unavailable(exc) from exc
    return StatsResponse(
        chunks_total=chunks_total,
        vector_backend=settings.vector_backend,
        embedding_backend=settings.embedding_backend,
    )


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=201,
    tags=["rag"],
    dependencies=[Depends(require_api_key)],
)
async def ingest(request: Request, file: UploadFile) -> IngestResponse:
    settings = request.app.state.settings
    filename = file.filename or "documento.txt"
    # El formato se comprueba antes de leer el cuerpo: rechazar un .exe no
    # deberia costar primero almacenarlo entero.
    if not is_supported(filename):
        raise HTTPException(status_code=415, detail=str(unsupported_error(filename)))
    max_bytes = settings.max_upload_mb * 1024 * 1024
    content = await file.read(max_bytes + 1)  # nunca carga en memoria mas del limite
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Fichero > {settings.max_upload_mb} MB")
    # Extraer el PDF, calcular embeddings e indexar es bloqueante (CPU y E/S sincrona):
    # se ejecuta en el threadpool para no congelar el event loop ni el resto de peticiones.
    try:
        text = await run_in_threadpool(extract_text, filename, content)
    except UnsupportedFormatError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except DocumentParseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not text.strip():
        raise HTTPException(status_code=422, detail="El documento no contiene texto extraible")
    try:
        document_id, n_chunks = await run_in_threadpool(_rag(request).ingest_text, filename, text)
    except VectorStoreError as exc:
        raise _vector_store_unavailable(exc) from exc
    return IngestResponse(document_id=document_id, filename=filename, chunks_indexed=n_chunks)


@router.post(
    "/ask",
    response_model=AskResponse,
    tags=["rag"],
    dependencies=[Depends(require_api_key)],
)
def ask(request: Request, body: AskRequest) -> AskResponse:
    try:
        result = _rag(request).ask(body.question, top_k=body.top_k)
    except (httpx.HTTPError, LLMResponseError) as exc:
        # Ollama/OpenAI caido, timeout, 4xx/5xx del proveedor o una respuesta sin
        # texto utilizable: es un fallo de una dependencia (502), no un error
        # interno sin tratar (500 con traza).
        logger.warning("Fallo del backend LLM: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="El backend LLM no esta disponible") from exc
    except VectorStoreError as exc:
        raise _vector_store_unavailable(exc) from exc
    sources = [
        SourceChunk(
            document=str(h.metadata.get("document", "desconocido")),
            chunk_index=int(h.metadata.get("chunk_index", 0)),
            score=round(h.score, 4),
            snippet=h.text[:240],
        )
        for h in result.hits
    ]
    return AskResponse(answer=result.answer, sources=sources, llm_backend=result.llm_backend)
