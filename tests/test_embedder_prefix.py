"""Embedders add the query prefix a model was trained with, and say which model they are.

Giga-Embeddings-instruct expects an instruction before a query and nothing
before a document; a query sent without it lands far from the documents
(cosine to the prefixed query about 0.83 on real data).
"""

import json

import httpx
import pytest

from obsidian_rag.indexer import LMStudioEmbedder, OllamaEmbedder, create_embedder

GIGA = "giga-embeddings-instruct-480m"
GIGA_QUERY_PREFIX = "Instruct: Given a query, retrieve relevant passages\nQuery: "


class FakeServer:
    """Stands in for both local servers and records every text it is asked to embed."""

    def __init__(self):
        self.inputs = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        texts = payload["input"] if isinstance(payload["input"], list) else [payload["input"]]
        self.inputs.extend(texts)
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[0.1, 0.2] for _ in texts]})
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [0.1, 0.2]} for i, _ in enumerate(texts)]})


@pytest.fixture
def server():
    return FakeServer()


def with_fake(embedder, server):
    embedder.client.close()
    embedder.client = httpx.Client(transport=httpx.MockTransport(server))
    return embedder


@pytest.mark.parametrize("cls", [LMStudioEmbedder, OllamaEmbedder])
def test_giga_query_is_sent_with_its_instruction(cls, server):
    embedder = with_fake(cls(base_url="http://local.test", model=GIGA), server)
    embedder.embed("что такое ODD", task_type="search_query")
    assert server.inputs == [GIGA_QUERY_PREFIX + "что такое ODD"]


@pytest.mark.parametrize("cls", [LMStudioEmbedder, OllamaEmbedder])
def test_giga_document_is_sent_unchanged(cls, server):
    embedder = with_fake(cls(base_url="http://local.test", model=GIGA), server)
    embedder.embed("текст заметки")
    embedder.embed_batch(["первый", "второй"])
    assert server.inputs == ["текст заметки", "первый", "второй"]


def test_giga_rule_matches_the_published_model_name(server):
    embedder = with_fake(LMStudioEmbedder(base_url="http://local.test", model="ai-sage/Giga-Embeddings-instruct-480M-0826"), server)
    embedder.embed("q", task_type="search_query")
    assert server.inputs == [GIGA_QUERY_PREFIX + "q"]


@pytest.mark.parametrize("cls", [LMStudioEmbedder, OllamaEmbedder])
def test_model_without_a_rule_gets_no_prefix(cls, server):
    embedder = with_fake(cls(base_url="http://local.test", model="bge-m3:latest"), server)
    embedder.embed("q", task_type="search_query")
    embedder.embed("d")
    assert server.inputs == ["q", "d"]


def test_embedder_names_its_provider_and_model():
    assert create_embedder(provider="ollama", model="bge-m3:latest").model_id == "ollama:bge-m3:latest"
    assert create_embedder(provider="lmstudio", model=GIGA).model_id == f"lmstudio:{GIGA}"
