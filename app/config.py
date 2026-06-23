import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    qdrant_url: str
    qdrant_collection: str
    markdown_dir: str
    embedding_provider: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    chat_base_url: str
    chat_api_key: str
    chat_model: str
    chat_temperature: float
    top_k: int


def get_settings() -> Settings:
    return Settings(
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "employee_markdown_knowledge_base"),
        markdown_dir=os.getenv("MARKDOWN_DIR", "data/employees"),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "huggingface"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        chat_base_url=os.getenv("CHAT_BASE_URL", "https://opencode.ai/zen/go/v1"),
        chat_api_key=os.getenv("CHAT_API_KEY", ""),
        chat_model=os.getenv("CHAT_MODEL", "deepseek-v4-flash"),
        chat_temperature=float(os.getenv("CHAT_TEMPERATURE", "0")),
        top_k=int(os.getenv("TOP_K", "5")),
    )
