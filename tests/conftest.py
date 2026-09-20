import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        environment="test",
        embedding_backend="hashing",
        vector_backend="memory",
        llm_backend="extractive",
        chunk_size=300,
        chunk_overlap=50,
    )


@pytest.fixture()
def client(test_settings: Settings):
    app = create_app(test_settings)
    with TestClient(app) as c:
        yield c
