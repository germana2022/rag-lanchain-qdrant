import re
from collections import Counter

from langchain_qdrant import QdrantVectorStore

from app.config import get_settings
from app.embeddings import get_embeddings


def build_employee_filter(employee_id: str | None):
    if not employee_id:
        return None

    return {
        "must": [
            {
                "key": "metadata.employee_id",
                "match": {"value": employee_id.upper()},
            }
        ]
    }


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b[\w-]+\b", text.lower())


def _lexical_overlap_score(question: str, document_text: str) -> float:
    question_tokens = _tokenize(question)
    document_tokens = _tokenize(document_text)

    if not question_tokens or not document_tokens:
        return 0.0

    question_counts = Counter(question_tokens)
    document_counts = Counter(document_tokens)

    overlap = 0
    for token, count in question_counts.items():
        overlap += min(count, document_counts.get(token, 0))

    return overlap / len(question_tokens)


def _merge_retrieval_signals(question: str, scored_documents):
    reranked = []
    for rank, (document, dense_score) in enumerate(scored_documents):
        lexical_score = _lexical_overlap_score(question, document.page_content)
        reranked.append(
            (
                lexical_score,
                dense_score if dense_score is not None else 0.0,
                -rank,
                document,
            )
        )

    reranked.sort(reverse=True)
    return [item[-1] for item in reranked]


def search_documents(question: str, employee_id: str | None = None, k: int | None = None):
    settings = get_settings()
    embeddings = get_embeddings()
    top_k = k or settings.top_k
    fetch_k = max(top_k * 4, top_k)

    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
    )

    scored_documents = vector_store.similarity_search_with_score(
        query=question,
        k=fetch_k,
        filter=build_employee_filter(employee_id),
    )

    reranked_documents = _merge_retrieval_signals(question, scored_documents)
    return reranked_documents[:top_k]


if __name__ == "__main__":
    question = input("Question: ")
    employee_id = input("Employee ID optional, example EMP001: ").strip() or None

    results = search_documents(question=question, employee_id=employee_id)

    for index, doc in enumerate(results, start=1):
        print("\n" + "=" * 80)
        print(f"Result {index}")
        print(f"Source: {doc.metadata.get('source_file')}")
        print(f"Employee ID: {doc.metadata.get('employee_id')}")
        print("-" * 80)
        print(doc.page_content[:1000])
