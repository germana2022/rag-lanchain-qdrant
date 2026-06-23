from langchain_huggingface import HuggingFaceEmbeddings

from app.config import get_settings


def get_embeddings():
    """
    Returns the embedding model used for both indexing and search.

    Default: local HuggingFace embeddings, so this project does not require
    OpenAI credits for indexing PDFs.
    """
    settings = get_settings()

    if settings.embedding_provider.lower() != "huggingface":
        raise ValueError(
            "Only EMBEDDING_PROVIDER=huggingface is configured in this version. "
            "Use a local BGE model such as BAAI/bge-small-en-v1.5 or BAAI/bge-m3."
        )

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )
