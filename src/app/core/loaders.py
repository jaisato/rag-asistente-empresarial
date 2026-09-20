"""Extraccion de texto de los formatos soportados (.txt, .md, .pdf)."""

from __future__ import annotations

import io
from pathlib import Path


class UnsupportedFormatError(ValueError):
    pass


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def extract_text(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext in {".txt", ".md"}:
        return content.decode("utf-8", errors="replace")
    if ext == ".pdf":
        return _extract_pdf(content)
    raise UnsupportedFormatError(
        f"Formato no soportado: {ext or filename}. Soportados: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def _extract_pdf(content: bytes) -> str:
    from pypdf import PdfReader  # import perezoso

    reader = PdfReader(io.BytesIO(content))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)
