"""OllamaEmbedder talks to Ollama's /api/embed endpoint.

The older /api/embeddings endpoint answers 500 when the text is longer than
the model's context; /api/embed truncates the text instead.
"""

import json

import httpx
import pytest

from obsidian_rag.indexer import OllamaEmbedder


class FakeOllama:
    """Stands in for the Ollama server; knows only POST /api/embed."""

    def __init__(self):
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.url.path, json.loads(request.content)))
        if request.url.path != "/api/embed":
            return httpx.Response(404, json={"error": "not found"})
        return httpx.Response(200, json={"model": "bge-m3", "embeddings": [[0.1, 0.2, 0.3]]})


@pytest.fixture
def ollama():
    return FakeOllama()


def make_embedder(ollama: FakeOllama, model: str = "bge-m3") -> OllamaEmbedder:
    embedder = OllamaEmbedder(base_url="http://ollama.test", model=model)
    embedder.client.close()
    embedder.client = httpx.Client(transport=httpx.MockTransport(ollama))
    return embedder


def test_embed_returns_the_vector_from_the_embed_endpoint(ollama):
    embedder = make_embedder(ollama)

    assert embedder.embed("hello") == [0.1, 0.2, 0.3]
    assert ollama.requests == [("/api/embed", {"model": "bge-m3", "input": "hello"})]


def test_embed_sends_the_task_prefix_of_the_model(ollama):
    embedder = make_embedder(ollama, model="nomic-embed-text")

    embedder.embed("hello", task_type="search_query")

    assert ollama.requests[0][1]["input"] == "search_query: hello"


def test_embed_batch_returns_one_vector_per_text(ollama):
    embedder = make_embedder(ollama)

    assert embedder.embed_batch(["a", "b"]) == [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]
    assert [body["input"] for _, body in ollama.requests] == ["a", "b"]
