# RAG Markdown Indexer - LangChain + Qdrant + OpenCode-Go

This project indexes employee profiles written in **Markdown** and stores them in **Qdrant** using local HuggingFace/BGE embeddings. It can then answer questions using an OpenAI-compatible chat provider such as **OpenCode-Go**.

No OpenAI credits are required for indexing.

## Architecture

```text
Markdown employee files
        |
        v
LangChain document loader
        |
        v
Markdown-aware chunking
        |
        v
Local BGE embeddings
        |
        v
Qdrant vector database
        |
        v
Retriever + employee_id filter
        |
        v
OpenCode-Go chat model
        |
        v
Answer grounded in Markdown context
```

## Project structure

```text
rag-pdf-indexer/
|
├── app/
│   ├── api.py
│   ├── ask.py
│   ├── config.py
│   ├── embeddings.py
│   ├── ingest.py
│   ├── metadata.py
│   └── search.py
|
├── data/
│   └── employees/
│       └── EMP001.md
|
├── docs/
│   └── openapi.yaml
├── tests/
│   └── test_api.py
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

## 1. Start Qdrant

```bash
docker compose up -d
```

Qdrant will be available at:

```text
http://localhost:6333
```

## 2. Create Python virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation, use:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 3. Configure environment

Copy `.env.example` to `.env`:

```powershell
copy .env.example .env
```

Edit `.env`:

```env
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=employee_markdown_knowledge_base
MARKDOWN_DIR=data/employees

EMBEDDING_PROVIDER=huggingface
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

CHAT_BASE_URL=https://opencode.ai/zen/go/v1
CHAT_API_KEY=your_opencode_api_key_here
CHAT_MODEL=deepseek-v4-flash
```

## 4. Markdown employee format

Create employee files inside:

```text
data/employees/
```

Recommended file name:

```text
EMP001.md
EMP002.md
EMP003.md
```

Recommended Markdown format:

```markdown
---
employee_id: EMP001
employee_name: Juan Perez
department: Engineering
role: Senior Software Engineer
birthday: 1985-08-15
country: Bolivia
---

# Employee Profile: Juan Perez

## Personal Preferences

### Favorite Drinks

- Coffee
- Green tea

### Favorite Foods

- Sushi
- Pizza

## Hobbies

- Programming
- Hiking
- Reading technology books

## Gift Preferences

### Likes

- Mechanical keyboards
- Technical books
- Coffee accessories

### Dislikes

- Chocolate
- Strong perfumes

## Additional Notes

Juan prefers practical gifts over decorative gifts.
```

The YAML section between `---` is called **frontmatter**. It becomes metadata in Qdrant.

Important metadata:

```yaml
employee_id: EMP001
employee_name: Juan Perez
department: Engineering
birthday: 1985-08-15
```

## 5. Index Markdown files

```bash
python -m app.ingest
```

Expected output:

```text
Indexing completed successfully.
Markdown documents loaded: 1
Chunks indexed: X
Embedding model: BAAI/bge-small-en-v1.5
Qdrant collection: employee_markdown_knowledge_base
```

## 6. Search without chat model

This does not require `CHAT_API_KEY`.

```bash
python -m app.search
```

Example question:

```text
What gifts does Juan like?
```

Optional employee filter:

```text
EMP001
```

## 7. Ask the RAG assistant

This requires `CHAT_API_KEY`.

```bash
python -m app.ask
```

Example:

```text
Question: What would be a good birthday gift for Juan?
Employee ID optional, example EMP001: EMP001
```

Expected answer:

```text
Juan may like a mechanical keyboard, a technical book, or coffee accessories. Avoid chocolate and strong perfumes.
```

## Why Markdown instead of PDF?

Markdown is better for this use case because it is:

- Easy to edit.
- Easy to version with Git.
- Native for Obsidian.
- Cleaner for RAG indexing.
- Better for metadata through YAML frontmatter.
- Easier to chunk than PDF text.

## Obsidian integration

You can use this folder as part of an Obsidian vault:

```text
Obsidian Vault/
└── Employees/
    ├── EMP001.md
    ├── EMP002.md
    └── EMP003.md
```

Then set:

```env
MARKDOWN_DIR=path/to/your/Obsidian/Vault/Employees
```

The RAG system will index the Markdown files directly.

## Privacy note

Employee files may contain personal data. In production, add:

- Authentication.
- Authorization by role.
- Employee-level access control.
- Audit logs.
- Encryption at rest.
- Consent and data retention policies.

## 8. Run the HTTP API

Install the API dependencies from `requirements.txt` and start FastAPI:

```bash
uvicorn app.api:app --reload --port 8000
```

API documentation:

```text
Swagger UI: http://localhost:8000/docs
ReDoc:      http://localhost:8000/redoc
OpenAPI:   http://localhost:8000/openapi.json
Static:    docs/openapi.yaml
```

### Health check

```bash
curl http://localhost:8000/health
```

### Semantic search endpoint

`POST /search` retrieves relevant Markdown chunks from Qdrant. It does **not** call the chat model.

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"What gifts does Juan like?\",\"employee_id\":\"EMP001\",\"top_k\":5}"
```

### RAG answer endpoint

`POST /ask` retrieves context from Qdrant and sends it to the configured chat model.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"What would be a good birthday gift for Juan?\",\"employee_id\":\"EMP001\"}"
```

Expected response shape:

```json
{
  "question": "What would be a good birthday gift for Juan?",
  "answer": "A good gift for Juan would be...",
  "sources_count": 1,
  "sources": [
    {
      "source_file": "EMP001.md",
      "employee_id": "EMP001",
      "employee_name": "Juan Perez",
      "department": "Engineering",
      "content": "Juan likes..."
    }
  ]
}
```

## 9. Export static OpenAPI schema

FastAPI generates OpenAPI automatically. To export a static copy:

```bash
python scripts/export_openapi.py
```

Output:

```text
docs/openapi.json
```

A static OpenAPI YAML reference is also included at:

```text
docs/openapi.yaml
```

## 10. Run tests

The tests mock the RAG internals, so they do not require Qdrant or a chat API key.

```bash
pytest
```

Test coverage includes:

- `GET /health`
- `POST /search`
- `POST /ask`
- OpenAPI schema generation
