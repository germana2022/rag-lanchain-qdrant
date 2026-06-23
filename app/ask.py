from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.config import get_settings
from app.search import search_documents

PROMPT = ChatPromptTemplate.from_template(
    """
You are an internal RAG assistant.

Rules:
- Answer only with the context provided below.
- Do not invent information.
- If the context does not contain the answer, say: "I do not have enough information in the Markdown knowledge base."
- If the question is about employee preferences or gifts, avoid exposing unrelated sensitive personal data.

Context:
{context}

Question:
{question}
""".strip()
)


def get_chat_model():
    settings = get_settings()

    if not settings.chat_api_key:
        raise ValueError(
            "CHAT_API_KEY is required for the chat model. "
            "Set it in your .env file. Indexing and search do not require it."
        )

    return ChatOpenAI(
        api_key=settings.chat_api_key,
        base_url=settings.chat_base_url,
        model=settings.chat_model,
        temperature=settings.chat_temperature,
    )


def format_context(docs):
    blocks = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source_file", "unknown")
        page = doc.metadata.get("page", "unknown")
        employee_id = doc.metadata.get("employee_id", "")
        blocks.append(
            f"[Source {index}: {source}, employee_id={employee_id}]\n{doc.page_content}"
        )
    return "\n\n".join(blocks)


def ask(question: str, employee_id: str | None = None, k: int | None = None):
    docs = search_documents(question=question, employee_id=employee_id, k=k)
    context = format_context(docs)

    chain = PROMPT | get_chat_model()
    response = chain.invoke({"context": context, "question": question})

    return response.content, docs


if __name__ == "__main__":
    print("RAG Markdown Assistant")
    print("Type 'exit' to finish.\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in {"exit", "salir", "quit"}:
            break

        employee_id = input("Employee ID optional, example EMP001: ").strip() or None
        answer, docs = ask(question=question, employee_id=employee_id)

        print("\nAnswer:")
        print(answer)
        print("\nSources:")
        for doc in docs:
            print(f"- {doc.metadata.get('source_file')}")
        print()
