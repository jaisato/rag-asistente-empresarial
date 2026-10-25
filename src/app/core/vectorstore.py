"""Almacenes vectoriales intercambiables: memoria (tests/dev) y Qdrant (produccion)."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class SearchHit:
    id: str
    score: float
    text: str
    metadata: dict[str, Any]


class VectorStore(Protocol):
    def upsert(self, vectors: list[list[float]], payloads: list[dict[str, Any]]) -> list[str]: ...

    def delete_by_document(self, document: str) -> None: ...

    def search(self, vector: list[float], top_k: int) -> list[SearchHit]: ...

    def count(self) -> int: ...


def _point_id(payload: dict[str, Any], index: int) -> str:
    doc = payload.get("document")
    chunk_idx = payload.get("chunk_index", index)
    if doc:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc}:{chunk_idx}"))
    return str(uuid.uuid4())


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


@dataclass
class InMemoryStore:
    """Busqueda exacta por similitud coseno. Suficiente para tests y datasets pequenos."""

    _vectors: list[list[float]] = field(default_factory=list)
    _payloads: list[dict[str, Any]] = field(default_factory=list)
    _ids: list[str] = field(default_factory=list)

    def delete_by_document(self, document: str) -> None:
        kept = [
            (i, v, p)
            for i, v, p in zip(self._ids, self._vectors, self._payloads, strict=False)
            if p.get("document") != document
        ]
        self._ids = [item[0] for item in kept]
        self._vectors = [item[1] for item in kept]
        self._payloads = [item[2] for item in kept]

    def upsert(self, vectors: list[list[float]], payloads: list[dict[str, Any]]) -> list[str]:
        ids = [_point_id(p, idx) for idx, p in enumerate(payloads)]
        existing = {point_id: pos for pos, point_id in enumerate(self._ids)}
        for point_id, vec, payload in zip(ids, vectors, payloads, strict=False):
            if point_id in existing:
                pos = existing[point_id]
                self._vectors[pos] = vec
                self._payloads[pos] = payload
            else:
                existing[point_id] = len(self._ids)
                self._ids.append(point_id)
                self._vectors.append(vec)
                self._payloads.append(payload)
        return ids

    def search(self, vector: list[float], top_k: int) -> list[SearchHit]:
        scored = [
            SearchHit(id=i, score=_cosine(vector, v), text=p.get("text", ""), metadata=p)
            for i, v, p in zip(self._ids, self._vectors, self._payloads, strict=False)
        ]
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        return len(self._ids)


class QdrantStore:
    """Adaptador de Qdrant (import perezoso). Crea la coleccion si no existe."""

    def __init__(self, url: str, collection: str, dim: int) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self._client = QdrantClient(url=url)
        self._collection = collection
        if not self._client.collection_exists(collection):
            self._client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def delete_by_document(self, document: str) -> None:
        from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

        self._client.delete(
            collection_name=self._collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="document", match=MatchValue(value=document))]
                )
            ),
        )

    def upsert(self, vectors: list[list[float]], payloads: list[dict[str, Any]]) -> list[str]:
        from qdrant_client.models import PointStruct

        ids = [_point_id(p, idx) for idx, p in enumerate(payloads)]
        points = [
            PointStruct(id=i, vector=v, payload=p)
            for i, v, p in zip(ids, vectors, payloads, strict=False)
        ]
        self._client.upsert(collection_name=self._collection, points=points)
        return ids

    def search(self, vector: list[float], top_k: int) -> list[SearchHit]:
        result = self._client.query_points(
            collection_name=self._collection, query=vector, limit=top_k, with_payload=True
        )
        hits: list[SearchHit] = []
        for point in result.points:
            payload = dict(point.payload or {})
            hits.append(
                SearchHit(
                    id=str(point.id),
                    score=float(point.score),
                    text=str(payload.get("text", "")),
                    metadata=payload,
                )
            )
        return hits

    def count(self) -> int:
        return int(self._client.count(collection_name=self._collection, exact=True).count)


def build_vector_store(backend: str, *, url: str, collection: str, dim: int) -> VectorStore:
    if backend == "memory":
        return InMemoryStore()
    if backend == "qdrant":
        return QdrantStore(url=url, collection=collection, dim=dim)
    raise ValueError(f"Backend vectorial desconocido: {backend}")
