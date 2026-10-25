"""CLI de ingesta masiva: indexa todos los documentos de un directorio via API.

Uso:
    python scripts/ingest.py --api http://localhost:8000 --dir data/samples
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import httpx

SUPPORTED = {".txt", ".md", ".pdf"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta masiva de documentos")
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--dir", default="data/samples")
    parser.add_argument("--api-key", default=os.getenv("RAG_API_KEY", ""))
    args = parser.parse_args()

    files = [p for p in Path(args.dir).rglob("*") if p.suffix.lower() in SUPPORTED]
    if not files:
        print(f"No hay documentos soportados en {args.dir}")
        return
    headers = {"X-API-Key": args.api_key} if args.api_key else None
    with httpx.Client(timeout=120, headers=headers) as client:
        for path in files:
            resp = client.post(
                f"{args.api}/ingest",
                files={"file": (path.name, path.read_bytes())},
            )
            resp.raise_for_status()
            data = resp.json()
            print(f"[OK] {path.name}: {data['chunks_indexed']} chunks")


if __name__ == "__main__":
    main()
