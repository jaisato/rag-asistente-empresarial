from app.config import Settings
from app.core.rag import build_rag_service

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
