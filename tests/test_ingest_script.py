"""El script de ingesta masiva envia la ruta relativa, no solo el nombre base."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ingest.py"


def _cargar_script():
    spec = importlib.util.spec_from_file_location("ingest_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_documentos_homonimos_en_carpetas_distintas_no_se_pisan(tmp_path):
    (tmp_path / "rrhh").mkdir()
    (tmp_path / "compras").mkdir()
    (tmp_path / "rrhh" / "readme.md").write_text("vacaciones", encoding="utf-8")
    (tmp_path / "compras" / "readme.md").write_text("proveedores", encoding="utf-8")
    (tmp_path / "compras" / "logo.png").write_bytes(b"\x89PNG")

    nombres = [nombre for nombre, _ in _cargar_script().listar_documentos(tmp_path)]

    # Antes se enviaba path.name y ambos llegaban como "readme.md": el segundo borraba al primero
    assert nombres == ["compras/readme.md", "rrhh/readme.md"]


def _ejecutar(monkeypatch, tmp_path, responder):
    import httpx

    modulo = _cargar_script()
    enviados = []

    def manejador(request: httpx.Request) -> httpx.Response:
        nombre = request.read().split(b'filename="', 1)[1].split(b'"', 1)[0].decode()
        enviados.append(nombre)
        return responder(nombre)

    cliente_real = httpx.Client
    monkeypatch.setattr(
        modulo.httpx,
        "Client",
        lambda **kwargs: cliente_real(transport=httpx.MockTransport(manejador), **kwargs),
    )
    argv = ["ingest.py", "--api", "http://api.test", "--dir", str(tmp_path)]
    monkeypatch.setattr("sys.argv", argv)
    return modulo, enviados


def test_un_fichero_rechazado_no_corta_la_ingesta_del_resto(monkeypatch, tmp_path, capsys):
    import httpx
    import pytest

    for nombre in ("a.md", "b.pdf", "c.md"):
        (tmp_path / nombre).write_bytes(b"contenido")

    def responder(nombre):
        if nombre == "b.pdf":
            return httpx.Response(422, json={"detail": "PDF no valido o ilegible"})
        return httpx.Response(201, json={"chunks_indexed": 1})

    modulo, enviados = _ejecutar(monkeypatch, tmp_path, responder)
    with pytest.raises(SystemExit) as salida:
        modulo.main()
    # Antes raise_for_status() cortaba en b.pdf y c.md no llegaba a enviarse.
    assert enviados == ["a.md", "b.pdf", "c.md"]
    assert "1 de 3" in str(salida.value.code)
    salida_estandar = capsys.readouterr().out
    assert "[ERROR] b.pdf: HTTP 422 PDF no valido o ilegible" in salida_estandar
    assert "[OK] c.md" in salida_estandar


def test_un_fallo_que_afecta_a_todos_corta_la_ingesta(monkeypatch, tmp_path):
    import httpx
    import pytest

    for nombre in ("a.md", "b.md"):
        (tmp_path / nombre).write_bytes(b"contenido")

    modulo, enviados = _ejecutar(
        monkeypatch, tmp_path, lambda _: httpx.Response(401, json={"detail": "API key invalida"})
    )
    with pytest.raises(httpx.HTTPStatusError):
        modulo.main()
    assert enviados == ["a.md"]
