import pytest

from app.core.vectorstore import (
    UPSERT_BATCH_SIZE,
    InMemoryStore,
    QdrantStore,
    VectorStoreError,
)


def test_upsert_y_count():
    store = InMemoryStore()
    ids = store.upsert([[1.0, 0.0], [0.0, 1.0]], [{"text": "a"}, {"text": "b"}])
    assert len(ids) == 2
    assert store.count() == 2


def test_search_ordena_por_similitud():
    store = InMemoryStore()
    store.upsert(
        [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]],
        [{"text": "eje x"}, {"text": "eje y"}, {"text": "casi x"}],
    )
    hits = store.search([1.0, 0.0], top_k=2)
    assert [h.text for h in hits] == ["eje x", "casi x"]
    assert hits[0].score >= hits[1].score


def test_top_k_limita_resultados():
    store = InMemoryStore()
    store.upsert([[float(i), 1.0] for i in range(10)], [{"text": str(i)} for i in range(10)])
    assert len(store.search([1.0, 1.0], top_k=3)) == 3


def _payload(doc, idx, ingest_id=None):
    payload = {"text": f"{doc}-{idx}", "document": doc, "chunk_index": idx}
    if ingest_id:
        payload["ingest_id"] = ingest_id
    return payload


def test_delete_by_document_por_ingesta():
    store = InMemoryStore()
    store.upsert([[1.0, 0.0]] * 2, [_payload("a.md", 0, "v1"), _payload("a.md", 1, "v1")])
    store.upsert([[1.0, 0.0]], [_payload("a.md", 0, "v2")])
    store.upsert([[1.0, 0.0]], [_payload("b.md", 0)])
    assert store.count() == 4

    store.delete_by_document("a.md", keep_ingest_id="v2")
    assert sorted(p["text"] + p.get("ingest_id", "") for p in store._payloads) == [
        "a.md-0v2",
        "b.md-0",
    ]
    store.delete_by_document("a.md", ingest_id="otra")
    assert store.count() == 2
    store.delete_by_document("a.md", ingest_id="v2")
    assert [p["document"] for p in store._payloads] == ["b.md"]


def test_publish_deja_visible_solo_la_version_nueva():
    store = InMemoryStore()
    store.upsert([[1.0, 0.0]], [_payload("a.md", 0)])  # ingesta anterior a los ingest_id
    store.upsert([[1.0, 0.0]], [_payload("a.md", 0, "v1")])
    store.upsert([[1.0, 0.0]], [{**_payload("a.md", 0, "v2"), "hidden": True}])
    store.upsert([[1.0, 0.0]], [_payload("b.md", 0, "v1")])

    def visibles():
        return sorted(h.text + h.metadata.get("ingest_id", "") for h in store.search([1.0, 0.0], 9))

    assert visibles() == ["a.md-0", "a.md-0v1", "b.md-0v1"]
    store.publish("a.md", "v2")
    assert visibles() == ["a.md-0v2", "b.md-0v1"]
    assert store.count() == 4  # lo oculto sigue hasta que se borra


class _FakeQdrantClient:
    def __init__(self, fail_on_call=None):
        self.upserts = []
        self.deletes = []
        self.batches = []
        self.query_filters = []
        self.fail_on_call = fail_on_call

    def batch_update_points(self, collection_name, update_operations):
        self.batches.append(update_operations)

    def query_points(self, collection_name, query, query_filter, limit, with_payload):
        from types import SimpleNamespace

        self.query_filters.append(query_filter)
        return SimpleNamespace(points=[])

    def count(self, collection_name, count_filter, exact):
        from types import SimpleNamespace

        self.query_filters.append(count_filter)
        return SimpleNamespace(count=3)

    def upsert(self, collection_name, points):
        if self.fail_on_call is not None and len(self.upserts) == self.fail_on_call:
            from qdrant_client.http.exceptions import ResponseHandlingException

            raise ResponseHandlingException(TimeoutError("timed out"))
        self.upserts.append(points)

    def delete(self, collection_name, points_selector):
        self.deletes.append(points_selector.filter)


def _qdrant_store(client):
    store = QdrantStore.__new__(QdrantStore)
    store._client = client
    store._collection = "test"
    return store


def test_qdrant_upsert_por_lotes():
    # Un documento de miles de chunks en una sola peticion superaba los 32 MB que Qdrant
    # acepta por defecto (o el timeout del cliente) y no se indexaba.
    client = _FakeQdrantClient()
    store = _qdrant_store(client)
    n = UPSERT_BATCH_SIZE * 2 + 3
    ids = store.upsert([[0.1, 0.2]] * n, [_payload("big.txt", i, "v1") for i in range(n)])
    assert len(ids) == len(set(ids)) == n
    assert [len(batch) for batch in client.upserts] == [UPSERT_BATCH_SIZE, UPSERT_BATCH_SIZE, 3]


def test_qdrant_errores_como_vector_store_error_y_filtro_de_borrado():
    store = _qdrant_store(_FakeQdrantClient(fail_on_call=1))
    with pytest.raises(VectorStoreError):
        store.upsert([[0.1]] * 300, [_payload("big.txt", i, "v1") for i in range(300)])

    client = _FakeQdrantClient()
    _qdrant_store(client).delete_by_document("a.md", keep_ingest_id="v2")
    (flt,) = client.deletes
    assert [(c.key, c.match.value) for c in flt.must] == [("document", "a.md")]
    assert [(c.key, c.match.value) for c in flt.must_not] == [("ingest_id", "v2")]


def _condiciones(conditions):
    return [(c.key, c.match.value) for c in conditions or []]


def test_qdrant_publish_en_una_peticion_y_busqueda_sin_lo_oculto():
    # Ocultar lo anterior y mostrar lo nuevo va en una sola peticion, en ese orden: si no se
    # aplica, sigue visible solo la version anterior.
    client = _FakeQdrantClient()
    store = _qdrant_store(client)
    store.publish("a.md", "v2")
    ((ocultar, mostrar),) = client.batches
    assert ocultar.set_payload.payload == {"hidden": True}
    assert _condiciones(ocultar.set_payload.filter.must) == [("document", "a.md")]
    assert _condiciones(ocultar.set_payload.filter.must_not) == [("ingest_id", "v2")]
    assert mostrar.set_payload.payload == {"hidden": False}
    assert _condiciones(mostrar.set_payload.filter.must) == [
        ("document", "a.md"),
        ("ingest_id", "v2"),
    ]

    store.search([0.1, 0.2], top_k=3)
    (flt,) = client.query_filters
    assert _condiciones(flt.must_not) == [("hidden", True)]


def test_is_visible_mira_la_version_sin_ocultar():
    store = InMemoryStore()
    store.upsert([[1.0, 0.0]], [{**_payload("a.md", 0, "v2"), "hidden": True}])
    assert not store.is_visible("a.md", "v2")
    store.publish("a.md", "v2")
    assert store.is_visible("a.md", "v2") and not store.is_visible("b.md", "v2")

    client = _FakeQdrantClient()
    assert _qdrant_store(client).is_visible("a.md", "v2")
    (flt,) = client.query_filters
    assert _condiciones(flt.must) == [("document", "a.md"), ("ingest_id", "v2")]
    assert _condiciones(flt.must_not) == [("hidden", True)]
