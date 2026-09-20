import io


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
