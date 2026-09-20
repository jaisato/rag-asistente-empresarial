import pytest

from app.core.chunking import chunk_text


def test_texto_vacio_devuelve_cero_chunks():
    assert chunk_text("") == []


def test_texto_corto_un_solo_chunk():
    chunks = chunk_text("Hola mundo. Esto es una prueba.", chunk_size=200, overlap=20)
    assert len(chunks) == 1
    assert chunks[0].index == 0


def test_respeta_tamano_maximo():
    text = "\n\n".join(f"Parrafo {i} con contenido de ejemplo suficiente." for i in range(50))
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)


def test_parrafo_mas_largo_que_chunk_se_trocea_con_solape():
    text = "palabra " * 500  # ~4000 caracteres sin saltos de parrafo
    chunks = chunk_text(text, chunk_size=400, overlap=100)
    assert len(chunks) > 5
    assert all(len(c.text) <= 400 for c in chunks)


def test_indices_consecutivos():
    text = "\n\n".join("Contenido " * 30 for _ in range(10))
    chunks = chunk_text(text, chunk_size=250, overlap=40)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_parametros_invalidos():
    with pytest.raises(ValueError):
        chunk_text("hola", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("hola", chunk_size=100, overlap=100)


def test_high_overlap_keeps_every_chunk_within_size_budget():
    from app.core.chunking import chunk_text
    text = "abcdefghijklmnopqrstuvwx" * 3
    chunks = chunk_text(text, chunk_size=20, overlap=18)
    assert chunks
    assert all(0 < len(chunk.text) <= 20 for chunk in chunks)
    assert chunks[-1].text.endswith(text[-5:])
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
