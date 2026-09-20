"""Esquemas Pydantic de entrada/salida de la API."""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000, description="Pregunta del usuario")
    top_k: int | None = Field(None, ge=1, le=20, description="Numero de fragmentos a recuperar")


class SourceChunk(BaseModel):
    document: str
    chunk_index: int
    score: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    llm_backend: str


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunks_indexed: int


class StatsResponse(BaseModel):
    chunks_total: int
    vector_backend: str
    embedding_backend: str


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
