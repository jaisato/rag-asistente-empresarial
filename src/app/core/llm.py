"""Clientes LLM intercambiables.

- ExtractiveLLM: sintesis extractiva sin dependencias externas (demo/tests/offline).
- OllamaLLM: modelos locales servidos por Ollama (sin coste por token, datos en casa).
- OpenAICompatLLM: cualquier API compatible con OpenAI (OpenAI, Azure OpenAI, vLLM...).
"""

from __future__ import annotations

import re
from typing import Protocol

import httpx


class LLMClient(Protocol):
    name: str

    def generate(self, prompt: str, question: str, context_chunks: list[str]) -> str: ...


class ExtractiveLLM:
    """Selecciona las frases del contexto mas relevantes para la pregunta.

    No sustituye a un LLM generativo, pero permite ejecutar el sistema completo
    (ingesta -> retrieval -> respuesta con citas) sin GPU ni claves de API.
    """

    name = "extractive"

    def generate(self, prompt: str, question: str, context_chunks: list[str]) -> str:
        q_tokens = set(re.findall(r"\w+", question.lower(), flags=re.UNICODE))
        q_tokens = {t for t in q_tokens if len(t) > 2}
        sentences: list[tuple[float, str]] = []
        for chunk in context_chunks:
            for sent in re.split(r"(?<=[.!?])\s+|\n", chunk):
                sent = sent.strip()
                if len(sent) < 15:
                    continue
                s_tokens = set(re.findall(r"\w+", sent.lower(), flags=re.UNICODE))
                overlap = len(q_tokens & s_tokens)
                if overlap:
                    sentences.append((overlap / (len(q_tokens) or 1), sent))
        sentences.sort(key=lambda x: x[0], reverse=True)
        top = [s for _, s in sentences[:4]]
        if not top:
            return (
                "No he encontrado informacion suficiente en la documentacion indexada "
                "para responder a esa pregunta."
            )
        return "Segun la documentacion indexada: " + " ".join(top)


class OllamaLLM:
    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout_s: float = 60.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_s

    def generate(self, prompt: str, question: str, context_chunks: list[str]) -> str:
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(
                f"{self._base_url}/api/generate",
                json={"model": self._model, "prompt": prompt, "stream": False},
            )
            resp.raise_for_status()
            return str(resp.json().get("response", "")).strip()


class OpenAICompatLLM:
    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 60.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_s

    def generate(self, prompt: str, question: str, context_chunks: list[str]) -> str:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": "Eres un asistente corporativo riguroso."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
        }
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(
                f"{self._base_url}/chat/completions", json=body, headers=headers
            )
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"]).strip()


def build_llm(
    backend: str,
    *,
    ollama_url: str,
    ollama_model: str,
    openai_base_url: str,
    openai_api_key: str,
    openai_model: str,
    timeout_s: float,
) -> LLMClient:
    if backend == "extractive":
        return ExtractiveLLM()
    if backend == "ollama":
        return OllamaLLM(ollama_url, ollama_model, timeout_s)
    if backend == "openai":
        return OpenAICompatLLM(openai_base_url, openai_api_key, openai_model, timeout_s)
    raise ValueError(f"Backend LLM desconocido: {backend}")
