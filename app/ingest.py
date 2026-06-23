from pathlib import Path

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.embeddings import get_embeddings
from app.metadata import build_markdown_metadata, split_frontmatter


def load_markdown_documents(markdown_dir: str):
    markdown_paths = sorted(Path(markdown_dir).glob("**/*.md"))

    if not markdown_paths:
        raise FileNotFoundError(f"No Markdown files found in: {markdown_dir}")

    documents = []

    for markdown_path in markdown_paths:
        content = markdown_path.read_text(encoding="utf-8")
        frontmatter, body = split_frontmatter(content)
        metadata = build_markdown_metadata(markdown_path, frontmatter)

        documents.append(
            Document(
                page_content=body,
                metadata=metadata,
            )
        )

    return documents


def split_documents(documents, chunk_size: int, chunk_overlap: int):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def index_markdown(force_recreate: bool = True):
    settings = get_settings()

    documents = load_markdown_documents(settings.markdown_dir)
    chunks = split_documents(
        documents=documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    embeddings = get_embeddings()

    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        force_recreate=force_recreate,
    )

    print("Indexing completed successfully.")
    print(f"Markdown documents loaded: {len(documents)}")
    print(f"Chunks indexed: {len(chunks)}")
    print(f"Embedding model: {settings.embedding_model}")
    print(f"Qdrant collection: {settings.qdrant_collection}")
    print(f"Qdrant URL: {settings.qdrant_url}")


if __name__ == "__main__":
    index_markdown()
