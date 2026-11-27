from types import SimpleNamespace

import pytest

from app.config import Settings
from app.core.rag import build_rag_service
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


def test_publish_muestra_la_nueva_y_la_busqueda_solo_devuelve_la_mas_reciente():
    store = InMemoryStore()
    store.upsert([[1.0, 0.0]], [_payload("a.md", 0)])  # ingesta anterior a los ingest_id
    store.upsert([[1.0, 0.0]], [_payload("a.md", 0, "v1")])
    store.upsert([[1.0, 0.0]], [{**_payload("a.md", 0, "v2"), "hidden": True}])
    store.upsert([[1.0, 0.0]], [_payload("b.md", 0, "v1")])

    def visibles():
        return sorted(h.text + h.metadata.get("ingest_id", "") for h in store.search([1.0, 0.0], 9))

    # De a.md hay dos versiones visibles (la antigua sin ingest_id y v1): sale solo v1.
    assert visibles() == ["a.md-0v1", "b.md-0v1"]
    store.publish("a.md", "v2")  # v1 sigue visible hasta que se borre; v2 es mas reciente
    assert visibles() == ["a.md-0v2", "b.md-0v1"]
    assert store.count() == 4


def test_las_versiones_descartadas_no_dejan_la_busqueda_corta():
    store = InMemoryStore()
    for version in ("v1", "v2"):  # dos versiones visibles del mismo documento
        store.upsert([[1.0, 0.0]] * 3, [_payload("a.md", i, version) for i in range(3)])
    store.upsert([[0.9, 0.1]] * 3, [_payload("b.md", i, "v1") for i in range(3)])
    hits = store.search([1.0, 0.0], top_k=4)
    assert [h.metadata["ingest_id"] for h in hits if h.metadata["document"] == "a.md"] == ["v2"] * 3
    assert len(hits) == 4


class _FakeQdrantClient:
    def __init__(self, fail_on_call=None):
        self.upserts = []
        self.deletes = []
        self.set_payloads = []
        self.queries = []
        self.fail_on_call = fail_on_call

    def set_payload(self, collection_name, payload, points):
        self.set_payloads.append((payload, points.filter))

    def query_points(self, collection_name, query, query_filter, limit, with_payload):
        self.queries.append((query_filter, limit))
        return SimpleNamespace(points=[])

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


def test_qdrant_publish_solo_muestra_la_nueva_y_la_busqueda_pide_de_mas():
    from app.core.vectorstore import SEARCH_OVERFETCH

    client = _FakeQdrantClient()
    store = _qdrant_store(client)
    store.publish("a.md", "v2")
    ((payload, flt),) = client.set_payloads
    assert payload == {"hidden": False}
    assert _condiciones(flt.must) == [("document", "a.md"), ("ingest_id", "v2")]
    assert not flt.must_not  # la version anterior no se toca

    store.search([0.1, 0.2], top_k=3)
    ((flt, limit),) = client.queries
    assert _condiciones(flt.must_not) == [("hidden", True)]
    assert limit == 3 * SEARCH_OVERFETCH


class _QdrantEnMemoria:
    """Qdrant con estado para simular caidas: cada escritura es un paso, y cada operacion de un
    lote tambien (batch_update_points no es atomico). Con `caer_tras=k` se aplican k pasos y
    despues todo falla, lecturas incluidas, hasta `caido = False`; con `aplicar_al_caer`, el
    paso en el que cae se aplica y lo que se pierde es la respuesta."""

    def __init__(self):
        self.points = {}
        self.pasos = 0
        self.caer_tras = None
        self.aplicar_al_caer = False
        self.caido = False

    def _caida(self):
        from qdrant_client.http.exceptions import ResponseHandlingException

        return ResponseHandlingException(TimeoutError("caida simulada"))

    def _paso(self, aplicar):
        if self.caido:
            raise self._caida()
        if self.caer_tras is not None and self.pasos >= self.caer_tras:
            self.caido = True
            if self.aplicar_al_caer:
                aplicar()
            raise self._caida()
        self.pasos += 1
        aplicar()

    def _leer(self):
        if self.caido:
            raise self._caida()

    @staticmethod
    def _cumple(payload, flt):
        def casa(c):
            return payload.get(c.key) == c.match.value

        if flt is None:
            return True
        return all(casa(c) for c in flt.must or []) and not any(casa(c) for c in flt.must_not or [])

    def upsert(self, collection_name, points):
        self._paso(lambda: self.points.update({p.id: (p.vector, dict(p.payload)) for p in points}))

    def set_payload(self, collection_name, payload, points):
        def aplicar():
            for _, p in self.points.values():
                if self._cumple(p, points.filter):
                    p.update(payload)

        self._paso(aplicar)

    def batch_update_points(self, collection_name, update_operations):
        for op in update_operations:
            selector = SimpleNamespace(filter=op.set_payload.filter)
            self.set_payload(collection_name, op.set_payload.payload, selector)

    def delete(self, collection_name, points_selector):
        def aplicar():
            flt = points_selector.filter
            for i in [i for i, (_, p) in self.points.items() if self._cumple(p, flt)]:
                del self.points[i]

        self._paso(aplicar)

    def query_points(self, collection_name, query, query_filter, limit, with_payload):
        self._leer()
        def score(v):
            return sum(a * b for a, b in zip(query, v, strict=True))

        hits = [
            SimpleNamespace(id=i, score=score(v), payload=dict(p))
            for i, (v, p) in self.points.items()
            if self._cumple(p, query_filter)
        ]
        hits.sort(key=lambda h: h.score, reverse=True)
        return SimpleNamespace(points=hits[:limit])

    def count(self, collection_name, exact, count_filter=None):
        self._leer()
        found = sum(self._cumple(p, count_filter) for _, p in self.points.values())
        return SimpleNamespace(count=found)


DOC = "Vacaciones: 23 dias laborables al ano. " * 12


def _rag_sobre(client):
    rag = build_rag_service(
        Settings(
            embedding_backend="hashing", vector_backend="memory", llm_backend="extractive",
            chunk_size=120, chunk_overlap=20,
        )
    )  # fmt: skip
    rag.store = _qdrant_store(client)
    return rag


def _visibles(rag):
    hits = rag.store.search(rag.embedder.embed(["vacaciones"])[0], top_k=1000)
    return {h.metadata["ingest_id"] for h in hits}, len(hits)


@pytest.mark.parametrize("aplicar_al_caer", [False, True], ids=["sin_aplicar", "aplicado"])
def test_una_caida_en_cualquier_paso_de_la_reingesta_deja_una_sola_version_visible(aplicar_al_caer):
    # Qdrant no aplica un lote de forma atomica: con la version anterior, una caida entre
    # ocultar la version vieja y mostrar la nueva dejaba el documento sin ninguna visible.
    sano = _QdrantEnMemoria()
    rag = _rag_sobre(sano)
    _, n_chunks = rag.ingest_text("v.md", DOC)
    assert n_chunks > 1
    antes = sano.pasos
    rag.ingest_text("v.md", DOC.replace("23", "25"))
    pasos = sano.pasos - antes  # upsert, mostrar la nueva, borrar la anterior...

    for k in range(pasos):
        client = _QdrantEnMemoria()
        rag = _rag_sobre(client)
        rag.ingest_text("v.md", DOC)
        ((anterior,), _) = _visibles(rag)
        client.caer_tras, client.aplicar_al_caer = client.pasos + k, aplicar_al_caer
        try:
            rag.ingest_text("v.md", DOC.replace("23", "25"))
            fallo = False
        except VectorStoreError:
            fallo = True
        client.caido, client.caer_tras = False, None  # Qdrant vuelve

        visibles, n_hits = _visibles(rag)
        assert len(visibles) == 1 and n_hits == n_chunks, (k, visibles, n_hits)
        if not aplicar_al_caer:
            # 503 si y solo si se sigue sirviendo la version anterior
            assert fallo == (visibles == {anterior}), (k, fallo)
