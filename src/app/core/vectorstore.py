"""Almacenes vectoriales intercambiables: memoria (tests/dev) y Qdrant (produccion)."""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

# Puntos por peticion de upsert a Qdrant. Qdrant rechaza por defecto las peticiones de mas
# de 32 MB (service.max_request_size_mb) y el cliente espera 5 s por respuesta: un documento
# de unos MB (miles de chunks de 384 floats en JSON) en una sola peticion no llegaba a indexarse.
UPSERT_BATCH_SIZE = 256


class VectorStoreError(RuntimeError):
    """El almacen vectorial (Qdrant) no esta disponible o rechazo la operacion."""


@dataclass(frozen=True)
class SearchHit:
    id: str
    score: float
    text: str
    metadata: dict[str, Any]


class VectorStore(Protocol):
    def upsert(self, vectors: list[list[float]], payloads: list[dict[str, Any]]) -> list[str]: ...

    def delete_by_document(
        self,
        document: str,
        *,
        ingest_id: str | None = None,
        keep_ingest_id: str | None = None,
    ) -> None: ...

    def publish(self, document: str, ingest_id: str) -> None: ...

    def is_visible(self, document: str, ingest_id: str) -> bool: ...

    def search(self, vector: list[float], top_k: int) -> list[SearchHit]: ...

    def count(self) -> int: ...


def _point_id(payload: dict[str, Any], index: int) -> str:
    doc = payload.get("document")
    chunk_idx = payload.get("chunk_index", index)
    if doc:
        # Con ingest_id cada ingesta escribe puntos nuevos y la version anterior sigue entera
        # hasta que la nueva esta completa (ver RagService.ingest_text).
        ingest_id = payload.get("ingest_id")
        key = f"{doc}:{ingest_id}:{chunk_idx}" if ingest_id else f"{doc}:{chunk_idx}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, key))
    return str(uuid.uuid4())


def _is_deleted(
    payload: dict[str, Any], document: str, ingest_id: str | None, keep_ingest_id: str | None
) -> bool:
    if payload.get("document") != document:
        return False
    if ingest_id is not None and payload.get("ingest_id") != ingest_id:
        return False
    return keep_ingest_id is None or payload.get("ingest_id") != keep_ingest_id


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

    def delete_by_document(
        self,
        document: str,
        *,
        ingest_id: str | None = None,
        keep_ingest_id: str | None = None,
    ) -> None:
        """Borra los chunks de `document`: solo los de `ingest_id`, o todos menos los de
        `keep_ingest_id`, o todos si no se da ninguno."""
        kept = [
            (i, v, p)
            for i, v, p in zip(self._ids, self._vectors, self._payloads, strict=False)
            if not _is_deleted(p, document, ingest_id, keep_ingest_id)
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

    def publish(self, document: str, ingest_id: str) -> None:
        """Deja `ingest_id` como la unica version visible de `document` (ver QdrantStore)."""
        for payload in self._payloads:
            if payload.get("document") == document:
                payload["hidden"] = payload.get("ingest_id") != ingest_id

    def is_visible(self, document: str, ingest_id: str) -> bool:
        return any(
            p.get("document") == document
            and p.get("ingest_id") == ingest_id
            and not p.get("hidden")
            for p in self._payloads
        )

    def search(self, vector: list[float], top_k: int) -> list[SearchHit]:
        scored = [
            SearchHit(id=i, score=_cosine(vector, v), text=p.get("text", ""), metadata=p)
            for i, v, p in zip(self._ids, self._vectors, self._payloads, strict=False)
            if not p.get("hidden")
        ]
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        return len(self._ids)


@contextmanager
def _qdrant_errors() -> Iterator[None]:
    """Traduce los fallos del cliente de Qdrant (HTTP, timeout, respuesta inesperada)."""
    from qdrant_client.http.exceptions import ApiException

    try:
        yield
    except (ApiException, OSError) as exc:
        raise VectorStoreError(f"Qdrant: {type(exc).__name__}") from exc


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

    def delete_by_document(
        self,
        document: str,
        *,
        ingest_id: str | None = None,
        keep_ingest_id: str | None = None,
    ) -> None:
        from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

        must = [FieldCondition(key="document", match=MatchValue(value=document))]
        must_not = []
        if ingest_id is not None:
            must.append(FieldCondition(key="ingest_id", match=MatchValue(value=ingest_id)))
        if keep_ingest_id is not None:
            must_not.append(
                FieldCondition(key="ingest_id", match=MatchValue(value=keep_ingest_id))
            )
        with _qdrant_errors():
            self._client.delete(
                collection_name=self._collection,
                points_selector=FilterSelector(filter=Filter(must=must, must_not=must_not)),
            )

    def upsert(self, vectors: list[list[float]], payloads: list[dict[str, Any]]) -> list[str]:
        from qdrant_client.models import PointStruct

        ids = [_point_id(p, idx) for idx, p in enumerate(payloads)]
        points = [
            PointStruct(id=i, vector=v, payload=p)
            for i, v, p in zip(ids, vectors, payloads, strict=False)
        ]
        with _qdrant_errors():
            for start in range(0, len(points), UPSERT_BATCH_SIZE):
                self._client.upsert(
                    collection_name=self._collection,
                    points=points[start : start + UPSERT_BATCH_SIZE],
                )
        return ids

    def publish(self, document: str, ingest_id: str) -> None:
        """Oculta las demas versiones de `document` y muestra `ingest_id`, en una sola peticion.

        Si no llega a aplicarse, la version anterior sigue siendo la unica visible; las dos a la
        vez no lo son nunca (se oculta lo anterior antes de mostrar lo nuevo).
        """
        from qdrant_client.models import (
            FieldCondition,
            Filter,
            MatchValue,
            SetPayload,
            SetPayloadOperation,
        )

        doc = FieldCondition(key="document", match=MatchValue(value=document))
        this = FieldCondition(key="ingest_id", match=MatchValue(value=ingest_id))
        with _qdrant_errors():
            self._client.batch_update_points(
                collection_name=self._collection,
                update_operations=[
                    SetPayloadOperation(
                        set_payload=SetPayload(
                            payload={"hidden": True}, filter=Filter(must=[doc], must_not=[this])
                        )
                    ),
                    SetPayloadOperation(
                        set_payload=SetPayload(
                            payload={"hidden": False}, filter=Filter(must=[doc, this])
                        )
                    ),
                ],
            )

    def is_visible(self, document: str, ingest_id: str) -> bool:
        """Si la version `ingest_id` de `document` es la que se ve (publish aplicado)."""
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        flt = Filter(
            must=[
                FieldCondition(key="document", match=MatchValue(value=document)),
                FieldCondition(key="ingest_id", match=MatchValue(value=ingest_id)),
            ],
            must_not=[FieldCondition(key="hidden", match=MatchValue(value=True))],
        )
        with _qdrant_errors():
            found = self._client.count(
                collection_name=self._collection, count_filter=flt, exact=True
            )
        return found.count > 0

    def search(self, vector: list[float], top_k: int) -> list[SearchHit]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        visible = Filter(must_not=[FieldCondition(key="hidden", match=MatchValue(value=True))])
        with _qdrant_errors():
            result = self._client.query_points(
                collection_name=self._collection,
                query=vector,
                query_filter=visible,
                limit=top_k,
                with_payload=True,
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
        with _qdrant_errors():
            return int(self._client.count(collection_name=self._collection, exact=True).count)


def build_vector_store(backend: str, *, url: str, collection: str, dim: int) -> VectorStore:
    if backend == "memory":
        return InMemoryStore()
    if backend == "qdrant":
        return QdrantStore(url=url, collection=collection, dim=dim)
    raise ValueError(f"Backend vectorial desconocido: {backend}")
