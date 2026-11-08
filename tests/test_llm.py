import httpx
import pytest

from app.core import llm
from app.core.llm import LLMResponseError, OllamaLLM, OpenAICompatLLM


def _mock_clients(monkeypatch, payload, status=200):
    def handler(request):
        if isinstance(payload, bytes):
            return httpx.Response(status, content=payload)
        return httpx.Response(status, json=payload)

    real = httpx.Client
    monkeypatch.setattr(
        llm.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )


def _openai():
    return OpenAICompatLLM("http://llm.local/v1", "k", "modelo")


def _ollama():
    return OllamaLLM("http://ollama.local", "modelo")


def test_openai_devuelve_el_texto(monkeypatch):
    _mock_clients(monkeypatch, {"choices": [{"message": {"content": " Respuesta [1] "}}]})
    assert _openai().generate("p", "q", []) == "Respuesta [1]"


@pytest.mark.parametrize(
    "payload",
    [
        # content nulo (rechazo, filtro de contenido, tool calls): antes, "None".
        {"choices": [{"message": {"content": None, "refusal": "no"}}]},
        {"choices": [{"message": {"content": "   "}}]},
        {"choices": []},
        {"error": {"message": "cuota agotada"}},
        ["no es un objeto"],
        b"<html>proxy</html>",
    ],
)
def test_openai_sin_texto_utilizable_es_error(monkeypatch, payload):
    _mock_clients(monkeypatch, payload)
    with pytest.raises(LLMResponseError):
        _openai().generate("p", "q", [])


@pytest.mark.parametrize(
    "payload", [{"response": ""}, {"done": True}, ["lista"], b"no es json"]
)
def test_ollama_sin_texto_utilizable_es_error(monkeypatch, payload):
    _mock_clients(monkeypatch, payload)
    with pytest.raises(LLMResponseError):
        _ollama().generate("p", "q", [])


def test_ollama_devuelve_el_texto(monkeypatch):
    _mock_clients(monkeypatch, {"response": "Hola\n"})
    assert _ollama().generate("p", "q", []) == "Hola"


def test_respuesta_sin_texto_del_llm_es_502_en_ask(client, monkeypatch):
    _mock_clients(monkeypatch, {"choices": [{"message": {"content": None}}]})
    client.app.state.rag.llm = _openai()
    resp = client.post("/ask", json={"question": "horario de soporte"})
    assert resp.status_code == 502
    assert "None" not in resp.text
