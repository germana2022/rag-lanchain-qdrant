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


def search_documents(question: str, employee_id: str | None = None, k: int | None = None):
    settings = get_settings()
    embeddings = get_embeddings()

    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
    )

    return vector_store.similarity_search(
        query=question,
        k=k or settings.top_k,
        filter=build_employee_filter(employee_id),
    )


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
