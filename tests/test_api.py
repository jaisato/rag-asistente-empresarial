import io

import pytest


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["environment"] == "test"


def test_ingest_y_ask_flujo_completo(client):
    content = (
        b"# Manual de soporte\n\n"
        b"El horario de soporte tecnico es de 9:00 a 18:00 de lunes a viernes.\n\n"
        b"Para incidencias criticas existe un telefono de guardia disponible 24 horas."
    )
    resp = client.post("/ingest", files={"file": ("manual_soporte.md", io.BytesIO(content))})
    assert resp.status_code == 201
    data = resp.json()
    assert data["chunks_indexed"] >= 1

    resp = client.post("/ask", json={"question": "cual es el horario de soporte"})
    assert resp.status_code == 200
    body = resp.json()
    assert "9:00" in body["answer"]
    assert body["sources"]
    assert body["sources"][0]["document"] == "manual_soporte.md"
    assert body["llm_backend"] == "extractive"


def test_ingest_formato_no_soportado(client):
    resp = client.post("/ingest", files={"file": ("virus.exe", io.BytesIO(b"xx"))})
    assert resp.status_code == 415


def test_ingest_documento_vacio(client):
    resp = client.post("/ingest", files={"file": ("vacio.txt", io.BytesIO(b"   "))})
    assert resp.status_code == 422


def test_ask_validacion_entrada(client):
    resp = client.post("/ask", json={"question": "a"})
    assert resp.status_code == 422


def test_stats(client):
    resp = client.get("/stats")
    assert resp.status_code == 200
    assert resp.json()["vector_backend"] == "memory"


def _pdf_con_texto(texto: str) -> bytes:
    """PDF minimo de una pagina con `texto` (fuente Helvetica), con tabla xref valida."""
    stream = f"BT /F1 12 Tf 72 720 Td ({texto}) Tj ET".encode()
    objetos = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = []
    for n, obj in enumerate(objetos, start=1):
        offsets.append(len(pdf))
        pdf += f"{n} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(pdf)
    pdf += f"xref\n0 {len(objetos) + 1}\n0000000000 65535 f \n".encode()
    pdf += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    pdf += f"trailer\n<< /Size {len(objetos) + 1} /Root 1 0 R >>\n".encode()
    pdf += f"startxref\n{xref}\n%%EOF\n".encode()
    return pdf


def test_ingest_pdf_extrae_texto(client):
    pdf = _pdf_con_texto("El comite de seguridad se reune cada martes")
    resp = client.post("/ingest", files={"file": ("comite.pdf", io.BytesIO(pdf))})
    assert resp.status_code == 201
    assert resp.json()["chunks_indexed"] == 1


@pytest.mark.parametrize("algoritmo", ["AES-128", "AES-256"])
def test_ingest_pdf_con_permisos_restringidos_se_indexa(client, algoritmo):
    """Cifrado AES con contrasena de usuario vacia (solo restringe imprimir o copiar).

    Sin cryptography, pypdf lanzaba DependencyError, que no es un PyPdfError: 500.
    """
    from pypdf import PdfReader, PdfWriter

    original = _pdf_con_texto("El comite de seguridad se reune cada martes")
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(original)))
    writer.encrypt(user_password="", owner_password="propietario", algorithm=algoritmo)
    cifrado = io.BytesIO()
    writer.write(cifrado)

    resp = client.post("/ingest", files={"file": ("restringido.pdf", cifrado.getvalue())})
    assert resp.status_code == 201
    assert resp.json()["chunks_indexed"] == 1
    ask = client.post("/ask", json={"question": "cuando se reune el comite de seguridad"})
    assert "martes" in ask.json()["answer"]


def test_ingest_pdf_corrupto_422(client):
    resp = client.post("/ingest", files={"file": ("roto.pdf", io.BytesIO(b"%PDF-1.4 basura"))})
    assert resp.status_code == 422


def test_ingest_fichero_mayor_que_el_limite_413():
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    settings = Settings(environment="test", vector_backend="memory", max_upload_mb=1)
    with TestClient(create_app(settings)) as c:
        payload = b"a" * (1024 * 1024 + 1)
        resp = c.post("/ingest", files={"file": ("grande.txt", io.BytesIO(payload))})
    assert resp.status_code == 413


def test_ingest_rechaza_formato_antes_de_leer_el_cuerpo(client):
    """Un formato no soportado se corta por la extension, sin recorrer el cuerpo."""
    big = io.BytesIO(b"x" * (2 * 1024 * 1024))
    resp = client.post("/ingest", files={"file": ("payload.exe", big)})
    assert resp.status_code == 415


def test_reingestar_mismo_documento_no_duplica_chunks(client):
    content = b"Politica de vacaciones: cada empleado dispone de 23 dias laborables al ano."
    r1 = client.post("/ingest", files={"file": ("vacaciones.md", io.BytesIO(content))})
    assert r1.status_code == 201
    total_inicial = client.get("/stats").json()["chunks_total"]

    r2 = client.post("/ingest", files={"file": ("vacaciones.md", io.BytesIO(content))})
    assert r2.status_code == 201
    assert r1.json()["document_id"] == r2.json()["document_id"]
    assert client.get("/stats").json()["chunks_total"] == total_inicial


def test_reingestar_una_version_mas_corta_elimina_los_chunks_sobrantes(client):
    largo = ("Politica de vacaciones: 23 dias laborables al ano. " * 400).encode()
    r1 = client.post("/ingest", files={"file": ("vacaciones.md", io.BytesIO(largo))})
    assert r1.status_code == 201
    chunks_largo = r1.json()["chunks_indexed"]
    assert chunks_largo > 1
    antes = client.get("/stats").json()["chunks_total"]

    corto = b"Politica de vacaciones: 23 dias laborables al ano."
    r2 = client.post("/ingest", files={"file": ("vacaciones.md", io.BytesIO(corto))})
    assert r2.status_code == 201
    assert r2.json()["chunks_indexed"] == 1
    # La version nueva sustituye a la anterior entera: no quedan chunks huerfanos
    assert client.get("/stats").json()["chunks_total"] == antes - chunks_largo + 1


def test_autenticacion_por_api_key_en_endpoints_rag():
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    settings = Settings(environment="prod", vector_backend="memory", api_key="clave-rag")
    with TestClient(create_app(settings)) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/stats").status_code == 401
        assert c.post("/ask", json={"question": "horario de soporte"}).status_code == 401
        assert c.get("/stats", headers={"X-API-Key": "clave-rag"}).status_code == 200


def test_api_key_no_ascii_es_401_y_no_500():
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    settings = Settings(environment="prod", vector_backend="memory", api_key="clave-ñ")
    with TestClient(create_app(settings)) as c:
        # Cabecera con bytes no ASCII (latin-1) distinta de la clave: 401.
        otra = "clave-\xe9".encode("latin-1")
        assert c.get("/stats", headers={"X-API-Key": otra}).status_code == 401
        # La misma clave enviada en UTF-8 se acepta.
        assert c.get("/stats", headers={"X-API-Key": "clave-ñ".encode()}).status_code == 200


def test_fallo_del_backend_llm_devuelve_502(client):
    import httpx

    def boom(*_args, **_kwargs):
        raise httpx.ConnectError("sin conexion")

    client.app.state.rag.llm.generate = boom
    r = client.post("/ask", json={"question": "horario de soporte"})
    assert r.status_code == 502


def test_subida_grande_se_corta_antes_de_parsear_y_de_autenticar(monkeypatch):
    """El multipart se parseaba (y el fichero se volcaba a disco) antes del 401."""
    from fastapi.testclient import TestClient
    from starlette.formparsers import MultiPartParser

    from app.config import Settings
    from app.main import create_app

    parseos = []
    original = MultiPartParser.parse

    async def espia(self):
        parseos.append(1)
        return await original(self)

    monkeypatch.setattr(MultiPartParser, "parse", espia)
    settings = Settings(
        environment="prod", vector_backend="memory", api_key="clave-rag", max_upload_mb=1
    )
    with TestClient(create_app(settings)) as c:
        grande = io.BytesIO(b"a" * (2 * 1024 * 1024))
        resp = c.post("/ingest", files={"file": ("grande.txt", grande)})
        assert resp.status_code == 413
        assert parseos == []
        # Un fichero dentro del limite sigue llegando a la autenticacion.
        pequeno = io.BytesIO(b"Politica de vacaciones: 23 dias laborables al ano.")
        assert c.post("/ingest", files={"file": ("v.md", pequeno)}).status_code == 401


def test_cuerpo_sin_content_length_se_cuenta_mientras_llega(monkeypatch):
    from fastapi.testclient import TestClient

    from app.api import routes
    from app.config import Settings
    from app.main import create_app

    # El endpoint no llega a ejecutarse: el corte es al recibir, no en file.read().
    llamadas = []
    original = routes.is_supported
    monkeypatch.setattr(routes, "is_supported", lambda f: llamadas.append(f) or original(f))
    settings = Settings(environment="test", vector_backend="memory", max_upload_mb=1)
    boundary = "limite"

    def trozos():
        yield (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"grande.txt\"\r\nContent-Type: text/plain\r\n\r\n"
        ).encode()
        for _ in range(24):
            yield b"a" * (128 * 1024)
        yield f"\r\n--{boundary}--\r\n".encode()

    with TestClient(create_app(settings)) as c:
        resp = c.post(
            "/ingest",
            content=trozos(),
            headers={"content-type": f"multipart/form-data; boundary={boundary}"},
        )
    assert resp.status_code == 413
    assert llamadas == []


def test_ask_con_cuerpo_desmesurado_413(client):
    resp = client.post(
        "/ask",
        content=b'{"question": "' + b"a" * (2 * 1024 * 1024) + b'"}',
        headers={"content-type": "application/json"},
    )
    assert resp.status_code == 413


def test_subida_a_ingest_con_barra_final_usa_el_limite_de_ingest():
    """`/ingest/` recibia el limite del resto de rutas (1 MiB): 413 antes del 307 a `/ingest`."""
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    settings = Settings(environment="test", vector_backend="memory", max_upload_mb=2)
    # Mas de 1 MiB y menos que RAG_MAX_UPLOAD_MB (el relleno apenas cuesta indexarlo).
    contenido = b"Politica de vacaciones: 23 dias laborables al ano." + b"\n" * (1024 * 1024 + 4096)
    with TestClient(create_app(settings)) as c:
        directa = c.post("/ingest/", files={"file": ("v.md", contenido)}, follow_redirects=False)
        assert directa.status_code == 307
        assert directa.headers["location"].endswith("/ingest")
        # Un cliente que sigue la redireccion vuelve a subir el fichero, como antes.
        seguida = c.post("/ingest/", files={"file": ("v.md", contenido)})
        assert seguida.status_code == 201
        # Por encima del limite de /ingest se corta igual, con o sin barra final.
        grande = b"a" * (3 * 1024 * 1024)
        resp = c.post("/ingest/", files={"file": ("grande.txt", grande)}, follow_redirects=False)
        assert resp.status_code == 413


def test_almacen_vectorial_caido_es_503_y_no_500(client):
    from app.core.vectorstore import VectorStoreError

    class _StoreCaido:
        def _falla(self, *args, **kwargs):
            raise VectorStoreError("Qdrant: ResponseHandlingException")

        upsert = delete_by_document = search = count = _falla

    client.app.state.rag.store = _StoreCaido()
    resp = client.post("/ingest", files={"file": ("a.md", io.BytesIO(b"Texto del documento."))})
    assert resp.status_code == 503
    assert resp.json()["detail"] == "El almacen vectorial no esta disponible"
    assert client.post("/ask", json={"question": "que dice el documento"}).status_code == 503
    assert client.get("/stats").status_code == 503


def test_ingest_de_un_txt_utf16_se_puede_consultar(client):
    texto = "La política de teletrabajo permite dos días de trabajo remoto por semana."
    resp = client.post(
        "/ingest", files={"file": ("teletrabajo.txt", io.BytesIO(texto.encode("utf-16")))}
    )
    assert resp.status_code == 201
    resp = client.post("/ask", json={"question": "cuantos días de teletrabajo hay"})
    assert resp.status_code == 200
    # Antes se indexaba «ÿþL\x00a\x00 \x00p\x00o\x00l\x00í\x00...» y no se encontraba nada.
    assert "dos días de trabajo remoto" in resp.json()["answer"]
    assert "\x00" not in resp.json()["sources"][0]["snippet"]
