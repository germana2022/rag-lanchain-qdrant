from langchain_core.documents import Document
from fastapi.testclient import TestClient

from app.api import app
from app.search import _merge_retrieval_signals

client = TestClient(app)


def test_health_returns_runtime_configuration():
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "qdrant_collection" in body
    assert "embedding_model" in body
    assert "chat_model" in body


def test_search_returns_retrieved_chunks(monkeypatch):
    def fake_search_documents(question, employee_id=None, k=None):
        assert question == "What gifts does Juan like?"
        assert employee_id == "EMP001"
        assert k == 3
        return [
            Document(
                page_content="Juan likes mechanical keyboards and coffee accessories.",
                metadata={
                    "source_file": "EMP001.md",
                    "employee_id": "EMP001",
                    "employee_name": "Juan Perez",
                    "department": "Engineering",
                },
            )
        ]

    monkeypatch.setattr("app.api.search_documents", fake_search_documents)

    response = client.post(
        "/search",
        json={
            "question": "What gifts does Juan like?",
            "employee_id": "EMP001",
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["results_count"] == 1
    assert body["results"][0]["source_file"] == "EMP001.md"
    assert "mechanical keyboards" in body["results"][0]["content"]


def test_ask_returns_answer_and_sources(monkeypatch):
    def fake_ask(question, employee_id=None, k=None):
        assert question == "What should I buy for Juan?"
        assert employee_id == "EMP001"
        assert k is None
        return (
            "A good gift for Juan would be a mechanical keyboard or coffee accessories.",
            [
                Document(
                    page_content="Juan likes mechanical keyboards and coffee accessories.",
                    metadata={
                        "source_file": "EMP001.md",
                        "employee_id": "EMP001",
                        "employee_name": "Juan Perez",
                        "department": "Engineering",
                    },
                )
            ],
        )

    monkeypatch.setattr("app.api.ask", fake_ask)

    response = client.post(
        "/ask",
        json={
            "question": "What should I buy for Juan?",
            "employee_id": "EMP001",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert "mechanical keyboard" in body["answer"]
    assert body["sources_count"] == 1
    assert body["sources"][0]["employee_id"] == "EMP001"


def test_openapi_schema_contains_rag_endpoints():
    response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "RAG Markdown Employee Knowledge API"
    assert "/search" in schema["paths"]
    assert "/ask" in schema["paths"]
    assert "/health" in schema["paths"]


def test_hybrid_rerank_prefers_lexical_match():
    question = "What gifts does Juan like?"
    scored_documents = [
        (
            Document(
                page_content="Juan enjoys coffee accessories and mechanical keyboards.",
                metadata={"source_file": "EMP001.md"},
            ),
            0.2,
        ),
        (
            Document(
                page_content="This profile mentions travel and fitness only.",
                metadata={"source_file": "EMP002.md"},
            ),
            0.95,
        ),
    ]

    reranked = _merge_retrieval_signals(question, scored_documents)

    assert reranked[0].metadata["source_file"] == "EMP001.md"
