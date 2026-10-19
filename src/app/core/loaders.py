"""Extraccion de texto de los formatos soportados (.txt, .md, .pdf)."""

from __future__ import annotations

import io
from pathlib import Path


class UnsupportedFormatError(ValueError):
    pass


class DocumentParseError(ValueError):
    """El fichero tiene una extension soportada pero su contenido no se puede leer."""


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def is_supported(filename: str) -> bool:
    """Indica si la extension de `filename` esta soportada.

    Se consulta ANTES de leer el cuerpo de la peticion: rechazar un .exe de 20 MB
    no deberia costar leerlo entero primero.
    """
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS


def unsupported_error(filename: str) -> UnsupportedFormatError:
    ext = Path(filename).suffix.lower()
    return UnsupportedFormatError(
        f"Formato no soportado: {ext or filename}. Soportados: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def extract_text(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext in {".txt", ".md"}:
        return content.decode("utf-8", errors="replace")
    if ext == ".pdf":
        return _extract_pdf(content)
    raise unsupported_error(filename)


def _extract_pdf(content: bytes) -> str:
    from pypdf import PdfReader  # import perezoso
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
    except PyPdfError as exc:  # PDF corrupto, truncado o cifrado
        raise DocumentParseError(f"PDF no valido o ilegible: {exc}") from exc
    return "\n\n".join(pages)
