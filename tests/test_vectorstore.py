from app.core.vectorstore import InMemoryStore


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
