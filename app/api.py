from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.ask import ask
from app.config import get_settings
from app.search import search_documents


class SearchRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        examples=["What gifts does Juan like?"],
        description="Natural language question to search in the Markdown knowledge base.",
    )
    employee_id: Optional[str] = Field(
        default=None,
        examples=["EMP001"],
        description="Optional employee filter. When provided, retrieval is limited to this employee.",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        examples=[5],
        description="Optional number of chunks to retrieve. Defaults to TOP_K from .env.",
    )


class SourceResponse(BaseModel):
    source_file: Optional[str] = Field(default=None, examples=["EMP001.md"])
    employee_id: Optional[str] = Field(default=None, examples=["EMP001"])
    employee_name: Optional[str] = Field(default=None, examples=["Juan Perez"])
    department: Optional[str] = Field(default=None, examples=["Engineering"])
    content: str = Field(..., description="Retrieved Markdown chunk content.")


class SearchResponse(BaseModel):
    question: str
    results_count: int
    results: List[SourceResponse]


class AskResponse(BaseModel):
    question: str
    answer: str
    sources_count: int
    sources: List[SourceResponse]


class HealthResponse(BaseModel):
    status: str
    qdrant_url: str
    qdrant_collection: str
    embedding_model: str
    chat_model: str


def document_to_source(doc) -> SourceResponse:
    metadata = doc.metadata or {}
    return SourceResponse(
        source_file=metadata.get("source_file"),
        employee_id=metadata.get("employee_id"),
        employee_name=metadata.get("employee_name"),
        department=metadata.get("department"),
        content=doc.page_content,
    )


app = FastAPI(
    title="RAG Markdown Employee Knowledge API",
    version="1.1.0",
    description=(
        "API for semantic search and RAG answers over employee Markdown profiles. "
        "The API uses LangChain, local BGE embeddings, Qdrant, and an OpenAI-compatible chat provider such as OpenCode-Go."
    ),
    contact={"name": "RAG Platform Team"},
    license_info={"name": "Internal Use"},
    openapi_tags=[
        {
            "name": "Health",
            "description": "Service status and runtime configuration summary.",
        },
        {
            "name": "RAG",
            "description": "Semantic retrieval and LLM-grounded answers.",
        },
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        qdrant_url=settings.qdrant_url,
        qdrant_collection=settings.qdrant_collection,
        embedding_model=settings.embedding_model,
        chat_model=settings.chat_model,
    )


@app.post(
    "/search",
    response_model=SearchResponse,
    tags=["RAG"],
    summary="Search relevant Markdown chunks",
    description="Runs semantic search against Qdrant and returns the most relevant Markdown chunks. This endpoint does not call the chat model.",
)
def search(request: SearchRequest) -> SearchResponse:
    try:
        docs = search_documents(
            question=request.question,
            employee_id=request.employee_id,
            k=request.top_k,
        )
        results = [document_to_source(doc) for doc in docs]
        return SearchResponse(
            question=request.question,
            results_count=len(results),
            results=results,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post(
    "/ask",
    response_model=AskResponse,
    tags=["RAG"],
    summary="Ask a grounded RAG question",
    description="Retrieves context from Qdrant and sends a grounded prompt to the configured chat model.",
)
def ask_question(request: SearchRequest) -> AskResponse:
    try:
        answer, docs = ask(
            question=request.question,
            employee_id=request.employee_id,
            k=request.top_k,
        )
        sources = [document_to_source(doc) for doc in docs]
        return AskResponse(
            question=request.question,
            answer=answer,
            sources_count=len(sources),
            sources=sources,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
