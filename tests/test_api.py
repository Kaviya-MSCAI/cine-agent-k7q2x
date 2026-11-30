"""Tests for main.py: the API seen from a client.

- Chat endpoint: a normal answer, the response contract and input validation.
- Docs: / redirects to /docs, and the docs page loads with its styling.

Version: 1.0.0
Status:  Release candidate
"""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.chat_service import ChatService
from app.main import app, get_chat_service
from app.movie_store import MovieStore
from app.query_parser import QueryParser
from tests.conftest import FakeLlm


@pytest.fixture
def client(movie_store: MovieStore) -> Iterator[TestClient]:
    """An API client that uses the sample database and a fake LLM."""
    chat_service = ChatService(movie_store, QueryParser(movie_store.get_genres()), FakeLlm())
    app.dependency_overrides[get_chat_service] = lambda: chat_service
    yield TestClient(app)
    app.dependency_overrides.clear()


# ---------- Chat endpoint ----------


def test_chat_returns_answer_intent_and_movies(client: TestClient) -> None:
    response = client.post("/v1/chat", json={"message": "recommend action movies"})

    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "recommend"
    assert body["movies"][0]["title"] == "The Dark Knight"
    assert body["answer"] == "Here is a friendly answer."


def test_chat_response_has_the_documented_fields(client: TestClient) -> None:
    """The response contract: top-level fields and the short movie summary fields."""
    body = client.post("/v1/chat", json={"message": "tell me about Inception"}).json()
    assert set(body) == {"answer", "intent", "movies", "used_fallback"}
    assert set(body["movies"][0]) == {"id", "title", "release_year", "genres", "director", "rating"}


def test_chat_rejects_an_empty_message(client: TestClient) -> None:
    assert client.post("/v1/chat", json={"message": ""}).status_code == 422


# ---------- Docs ----------


def test_home_redirects_to_the_api_docs(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


def test_docs_page_is_styled(client: TestClient) -> None:
    """The docs page loads and includes its custom styling."""
    response = client.get("/docs")
    assert response.status_code == 200
    assert 'data-tag="Chat"' in response.text
