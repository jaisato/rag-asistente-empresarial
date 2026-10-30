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
