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


class _StoreQueCae(InMemoryStore):
    """Falla en las operaciones de `caidas`: "publish", "publish_aplicado" (se aplica y luego
    da error, como un timeout de la respuesta), "lectura" (is_visible), "limpieza" (borrar lo
    anterior) o "rollback" (borrar lo que se escribio de la version nueva)."""

    caidas: frozenset = frozenset()

    def publish(self, document, ingest_id):
        if "publish" in self.caidas:
            raise VectorStoreError("Qdrant: ResponseHandlingException")
        super().publish(document, ingest_id)
        if "publish_aplicado" in self.caidas:
            raise VectorStoreError("Qdrant: ResponseHandlingException")

    def is_visible(self, document, ingest_id):
        if "lectura" in self.caidas:
            raise VectorStoreError("Qdrant: ResponseHandlingException")
        return super().is_visible(document, ingest_id)

    def delete_by_document(self, document, *, ingest_id=None, keep_ingest_id=None):
        if ("limpieza" if keep_ingest_id else "rollback") in self.caidas:
            raise VectorStoreError("Qdrant: ResponseHandlingException")
        super().delete_by_document(document, ingest_id=ingest_id, keep_ingest_id=keep_ingest_id)


def _versiones_visibles(rag):
    hits = rag.store.search(rag.embedder.embed(["vacaciones"])[0], top_k=1000)
    return {h.metadata["ingest_id"] for h in hits}, len(hits)


def _dos_versiones(caidas):
    rag = _service()
    rag.store = _StoreQueCae()
    _, n_chunks = rag.ingest_text("vacaciones.md", DOC)
    (anterior,), _ = _versiones_visibles(rag)
    rag.store.caidas = frozenset(caidas)
    return rag, anterior, n_chunks


def test_si_falla_el_borrado_de_la_version_anterior_solo_se_ve_la_nueva():
    # Antes la excepcion salia (503) con las dos versiones completas en el indice, y /ask
    # podia mezclar fragmentos contradictorios de las dos.
    rag, anterior, n_chunks = _dos_versiones({"limpieza"})
    rag.ingest_text("vacaciones.md", DOC.replace("23", "25"))  # la ingesta si se ha hecho

    visibles, n_hits = _versiones_visibles(rag)
    assert anterior not in visibles and len(visibles) == 1 and n_hits == n_chunks
    assert "25 dias" in rag.ask("cuantos dias de vacaciones").answer
    rag.store.caidas = frozenset()
    rag.ingest_text("vacaciones.md", DOC)  # la siguiente ingesta borra lo que quedo oculto
    assert rag.store.count() == n_chunks


@pytest.mark.parametrize("caidas", [{"publish"}, {"publish", "rollback"}])
def test_si_falla_el_cambio_de_version_sigue_visible_solo_la_anterior(caidas):
    # 503 sin que la version nueva llegue a verse, aunque tampoco se pueda borrar.
    rag, anterior, n_chunks = _dos_versiones(caidas)
    with pytest.raises(VectorStoreError):
        rag.ingest_text("vacaciones.md", DOC.replace("23", "25"))

    assert _versiones_visibles(rag) == ({anterior}, n_chunks)
    assert "23 dias" in rag.ask("cuantos dias de vacaciones").answer


def test_publish_aplicado_con_error_en_la_respuesta_deja_la_nueva_y_no_es_503():
    # Un timeout de la respuesta con publish ya aplicado: antes se borraba la version nueva
    # cuando la anterior ya estaba oculta, y el documento desaparecia del indice.
    rag, anterior, n_chunks = _dos_versiones({"publish_aplicado"})
    rag.ingest_text("vacaciones.md", DOC.replace("23", "25"))  # la ingesta si se ha hecho

    visibles, n_hits = _versiones_visibles(rag)
    assert anterior not in visibles and len(visibles) == 1 and n_hits == n_chunks
    assert "25 dias" in rag.ask("cuantos dias de vacaciones").answer
    assert rag.store.count() == n_chunks  # y la anterior se borra


def test_publish_aplicado_sin_poder_leer_el_estado_es_503_con_una_sola_version_visible():
    rag, _, n_chunks = _dos_versiones({"publish_aplicado", "lectura"})
    with pytest.raises(VectorStoreError):
        rag.ingest_text("vacaciones.md", DOC.replace("23", "25"))

    visibles, n_hits = _versiones_visibles(rag)
    assert len(visibles) == 1 and n_hits == n_chunks
