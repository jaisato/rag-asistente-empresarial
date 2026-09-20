import math

from app.core.embeddings import HashingEmbedder, build_embedder


def test_dimension_correcta():
    emb = HashingEmbedder(dim=128)
    vecs = emb.embed(["hola mundo"])
    assert len(vecs) == 1
    assert len(vecs[0]) == 128


def test_determinista():
    emb = HashingEmbedder(dim=64)
    assert emb.embed(["politica de teletrabajo"]) == emb.embed(["politica de teletrabajo"])


def test_normalizado_l2():
    emb = HashingEmbedder(dim=64)
    vec = emb.embed(["compensacion de gastos por teletrabajo"])[0]
    norm = math.sqrt(sum(x * x for x in vec))
    assert abs(norm - 1.0) < 1e-9


def test_textos_similares_mas_cercanos_que_dispares():
    emb = HashingEmbedder(dim=384)
    a, b, c = emb.embed(
        [
            "compensacion economica por teletrabajo y gastos",
            "gastos y compensacion del teletrabajo",
            "receta de tortilla de patatas con cebolla",
        ]
    )
    sim_ab = sum(x * y for x, y in zip(a, b, strict=False))
    sim_ac = sum(x * y for x, y in zip(a, c, strict=False))
    assert sim_ab > sim_ac


def test_factory_rechaza_backend_desconocido():
    import pytest

    with pytest.raises(ValueError):
        build_embedder("inexistente", "m", 10)
