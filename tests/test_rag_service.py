import contextlib
import threading

import pytest

from app.config import Settings
from app.core.rag import build_rag_service
from app.core.vectorstore import InMemoryStore, VectorStoreError

DOC = """# Politica de vacaciones

Todo el personal dispone de 23 dias laborables de vacaciones al ano.

Las vacaciones se solicitan a traves del portal de RRHH con al menos 15 dias de antelacion.

## Guardias
La compensacion por semana de guardia es de 150 euros brutos."""


def _service():
    settings = Settings(
        embedding_backend="hashing", vector_backend="memory", llm_backend="extractive"
    )
    return build_rag_service(settings)


def test_ingesta_indexa_chunks():
    rag = _service()
    doc_id, n_chunks = rag.ingest_text("vacaciones.md", DOC)
    assert n_chunks >= 1
    assert rag.store.count() == n_chunks
    assert len(doc_id) == 36  # uuid4


def test_ask_recupera_fuente_correcta():
    rag = _service()
    rag.ingest_text("vacaciones.md", DOC)
    rag.ingest_text("otro.md", "Documento sobre la arquitectura de microservicios del sistema.")
    result = rag.ask("cuantos dias de vacaciones tengo")
    assert result.hits, "debe recuperar al menos un chunk"
    assert result.hits[0].metadata["document"] == "vacaciones.md"
    assert "23" in result.answer


def test_ask_sin_datos_no_rompe():
    rag = _service()
    result = rag.ask("pregunta sobre algo no indexado")
    assert "no" in result.answer.lower()


class _StoreQueFallaAMitad(InMemoryStore):
    """Escribe el primer chunk de la siguiente ingesta y falla, como un upsert cortado."""

    fallar = False

    def upsert(self, vectors, payloads):
        if self.fallar:
            super().upsert(vectors[:1], payloads[:1])
            raise VectorStoreError("Qdrant: ResponseHandlingException")
        return super().upsert(vectors, payloads)


def test_reingesta_fallida_conserva_la_version_anterior_entera():
    # Antes se borraban los chunks del documento y despues se escribian los nuevos: si el
    # upsert fallaba, el documento desaparecia del indice.
    settings = Settings(
        embedding_backend="hashing", vector_backend="memory", llm_backend="extractive",
        chunk_size=200, chunk_overlap=20,
    )
    rag = build_rag_service(settings)
    rag.store = _StoreQueFallaAMitad()
    _, n_chunks = rag.ingest_text("vacaciones.md", DOC)
    antes = sorted(p["text"] for p in rag.store._payloads)

    rag.store.fallar = True
    with pytest.raises(VectorStoreError):
        rag.ingest_text("vacaciones.md", "Version nueva.\n\n" + DOC.replace("23", "25"))

    assert rag.store.count() == n_chunks
    assert sorted(p["text"] for p in rag.store._payloads) == antes
    assert "23 dias" in rag.ask("cuantos dias de vacaciones").answer


def test_reingestas_simultaneas_del_mismo_documento_no_lo_borran():
    # Cada reingesta borra al final todo lo que no es suyo: si las dos escribian antes de que
    # ninguna borrase, cada una se llevaba la version de la otra y el documento desaparecia.
    rag = _service()
    _, n_chunks = rag.ingest_text("vacaciones.md", DOC)
    escrito = threading.Barrier(2, timeout=0.5)
    upsert = rag.store.upsert

    def upsert_y_espera(vectors, payloads):
        ids = upsert(vectors, payloads)
        with contextlib.suppress(threading.BrokenBarrierError):
            escrito.wait()  # sin el cerrojo, las dos ingestas llegan aqui antes de borrar
        return ids

    rag.store.upsert = upsert_y_espera
    hilos = [
        threading.Thread(target=rag.ingest_text, args=("vacaciones.md", DOC.replace("23", dias)))
        for dias in ("24", "25")
    ]
    for hilo in hilos:
        hilo.start()
    for hilo in hilos:
        hilo.join()

    assert rag.store.count() == n_chunks
    assert len({p["ingest_id"] for p in rag.store._payloads}) == 1
