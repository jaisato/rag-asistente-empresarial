"""Troceado (chunking) de texto con solape, respetando parrafos cuando es posible."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    index: int


def _split_paragraphs(text: str) -> list[str]:
    parts = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n")]
    return [p for p in parts if p]


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Divide `text` en fragmentos de ~chunk_size caracteres con solape `overlap`.

    Estrategia: se agrupan parrafos completos hasta agotar el presupuesto del chunk;
    los parrafos mas largos que `chunk_size` se cortan con ventana deslizante.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap debe cumplir 0 <= overlap < chunk_size")

    pieces: list[str] = []
    for para in _split_paragraphs(text):
        if len(para) <= chunk_size:
            pieces.append(para)
        else:
            step = chunk_size - overlap
            for start in range(0, len(para), step):
                window = para[start : start + chunk_size]
                if window.strip():
                    pieces.append(window.strip())
                if start + chunk_size >= len(para):
                    break

    chunks: list[Chunk] = []
    buffer = ""
    for piece in pieces:
        candidate = f"{buffer}\n\n{piece}".strip() if buffer else piece
        if len(candidate) <= chunk_size:
            buffer = candidate
            continue
        if buffer:
            chunks.append(Chunk(text=buffer, index=len(chunks)))
            tail = buffer[-overlap:] if overlap else ""
            buffer = f"{tail}\n\n{piece}".strip() if tail else piece
            while len(buffer) > chunk_size:
                chunks.append(Chunk(text=buffer[:chunk_size], index=len(chunks)))
                buffer = buffer[chunk_size - overlap :] if overlap else ""
        else:
            buffer = piece
    if buffer.strip():
        chunks.append(Chunk(text=buffer.strip(), index=len(chunks)))
    return chunks
