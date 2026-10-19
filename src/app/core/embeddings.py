"""Backends de embeddings intercambiables.

- HashingEmbedder: determinista, sin red ni modelos. Ideal para tests y entornos offline.
- FastEmbedEmbedder: modelo ONNX real (multilingue) via fastembed. Uso en produccion.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Bag-of-words con hashing trick + normalizacion L2. Determinista y rapido."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for token in re.findall(r"\w+", text.lower(), flags=re.UNICODE):
                # usedforsecurity=False: es el "hashing trick", no un resumen
                # criptografico. Sin esta marca, un host en modo FIPS aborta al
                # instanciar md5 y el backend offline deja de arrancar.
                digest = hashlib.md5(token.encode("utf-8"), usedforsecurity=False).hexdigest()
                vec[int(digest, 16) % self.dim] += 1.0
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            vectors.append([x / norm for x in vec])
        return vectors


class FastEmbedEmbedder:
    """Embeddings ONNX multilingues (import perezoso para no exigir la dependencia en tests)."""

    def __init__(self, model_name: str, dim: int) -> None:
        from fastembed import TextEmbedding  # import perezoso

        self._model = TextEmbedding(model_name=model_name)
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(x) for x in vec] for vec in self._model.embed(texts)]


def build_embedder(backend: str, model_name: str, dim: int) -> Embedder:
    if backend == "hashing":
        return HashingEmbedder(dim=dim)
    if backend == "fastembed":
        return FastEmbedEmbedder(model_name=model_name, dim=dim)
    raise ValueError(f"Backend de embeddings desconocido: {backend}")
