"""CLI de ingesta masiva: indexa todos los documentos de un directorio via API.

Uso:
    python scripts/ingest.py --api http://localhost:8000 --dir data/samples

Cada fichero se envia con su ruta relativa al directorio (`rrhh/readme.md`, no solo
`readme.md`): ese nombre es la identidad del documento en el indice y reingestarlo
reemplaza sus chunks, asi que dos ficheros homonimos de carpetas distintas no deben
pisarse entre si.

Un fichero que la API rechaza por su contenido (formato, tamano o PDF ilegible) se
informa y se sigue con el resto; al final el script sale con error si alguno fallo.
Cualquier otro fallo (API key, almacen vectorial caido...) afecta a todos y corta.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import httpx

SUPPORTED = {".txt", ".md", ".pdf"}
# Rechazos del propio fichero en POST /ingest: 413 (tamano), 415 (formato), 422 (sin
# texto o PDF ilegible). Antes el primero cortaba la ingesta y los demas no se enviaban.
ERRORES_DEL_FICHERO = {413, 415, 422}


def listar_documentos(base: Path | str) -> list[tuple[str, Path]]:
    """Devuelve (nombre relativo en formato POSIX, ruta) de cada documento soportado."""
    base = Path(base)
    return sorted(
        (path.relative_to(base).as_posix(), path)
        for path in base.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta masiva de documentos")
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--dir", default="data/samples")
    parser.add_argument("--api-key", default=os.getenv("RAG_API_KEY", ""))
    args = parser.parse_args()

    documentos = listar_documentos(args.dir)
    if not documentos:
        print(f"No hay documentos soportados en {args.dir}")
        return
    headers = {"X-API-Key": args.api_key} if args.api_key else None
    fallidos: list[str] = []
    with httpx.Client(timeout=120, headers=headers) as client:
        for nombre, path in documentos:
            resp = client.post(
                f"{args.api}/ingest",
                files={"file": (nombre, path.read_bytes())},
            )
            if resp.status_code in ERRORES_DEL_FICHERO:
                fallidos.append(nombre)
                print(f"[ERROR] {nombre}: HTTP {resp.status_code} {_detalle(resp)}")
                continue
            resp.raise_for_status()
            data = resp.json()
            print(f"[OK] {nombre}: {data['chunks_indexed']} chunks")
    if fallidos:
        raise SystemExit(f"{len(fallidos)} de {len(documentos)} documentos no se indexaron")


def _detalle(resp: httpx.Response) -> str:
    try:
        return str(resp.json().get("detail", ""))
    except (ValueError, AttributeError):
        return resp.text[:200]


if __name__ == "__main__":
    main()
