# ChanduRAGSearcher

**A document-grounded RAG workspace built with FastAPI, LangGraph, Qdrant Cloud, PostgreSQL, Amazon S3, and NVIDIA Nemotron.**

ChanduRAGSearcher turns uploaded documents into a searchable knowledge base. It extracts text, creates overlapping chunks, generates embeddings, indexes those vectors in Qdrant, and uses a LangGraph workflow to retrieve relevant passages before generating an answer with source references.

The application is designed as an engineering project for exploring the end-to-end mechanics of a retrieval-augmented generation system: ingestion, vector search, tenant-aware filtering, model routing, conversation history, operational state, and guardrails.

---

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Repository layout](#repository-layout)
- [Prerequisites](#prerequisites)
- [Configuration](#configuration)
- [Database setup](#database-setup)
- [Run locally](#run-locally)
- [Using the application](#using-the-application)
- [HTTP API](#http-api)
- [Document ingestion lifecycle](#document-ingestion-lifecycle)
- [Access-control model](#access-control-model)
- [Tests](#tests)
- [Operational notes and limitations](#operational-notes-and-limitations)
- [Troubleshooting](#troubleshooting)

## What it does

- **Document ingestion:** accepts PDF, DOCX, TXT, and Markdown files.
- **Object storage:** stores uploaded source files in Amazon S3 using short-lived presigned upload URLs.
- **Text processing:** extracts text and splits it into overlapping chunks.
- **Embedding generation:** uses OpenAI `text-embedding-3-small` with a configurable 1,536-dimensional output.
- **Vector retrieval:** indexes and searches document chunks in Qdrant Cloud using cosine similarity.
- **Answer generation:** routes generation to NVIDIA Nemotron first and falls back to OpenAI GPT-4o mini if the primary provider fails.
- **Conversation context:** persists recent conversation turns in PostgreSQL.
- **Tenant and document filtering:** applies tenant, owner, and group filters to vector retrieval.
- **Guardrails:** includes deterministic checks for selected prompt-injection patterns and sensitive output.
- **Human review records:** flags selected action-oriented requests for an administrator decision; approval records do not execute actions.
- **Operational visibility:** stores ingestion status and progress, audit events, feedback, and optional GlassFlow RIUS traces.

## Architecture

```mermaid
flowchart TD
    B[Browser UI] -->|request upload URL| API[FastAPI application]
    API -->|create document record| PG[(PostgreSQL)]
    API -->|presigned PUT URL| B
    B -->|direct file upload| S3[(Amazon S3)]
    B -->|complete upload| API
    API -->|schedule process_s3_key in-process| BG[FastAPI BackgroundTasks]
    BG -->|download original object| S3
    BG --> P[PDF / DOCX / TXT / MD extraction]
    P --> C[1,200-character chunks · 180 overlap]
    C --> E[OpenAI text-embedding-3-small]
    E --> Q[(Qdrant Cloud)]
    B -->|POST /api/chat| API
    API --> G[LangGraph workflow]
    G -->|query embedding + ACL filters| Q
    G --> N[NVIDIA Nemotron primary]
    N -. provider failure .-> O[OpenAI GPT-4o mini fallback]
    G --> PG
    API --> RIUS[Optional GlassFlow RIUS tracing]
    BG --> PG
    classDef ui fill:#e8f1ff,stroke:#356ac3,color:#142b4d,stroke-width:1.5px
    classDef api fill:#f1eaff,stroke:#7952b3,color:#30204b
    classDef storage fill:#e6f5ed,stroke:#27835a,color:#153d2b
    classDef pipeline fill:#fff2d9,stroke:#b7791f,color:#4a3210
    classDef model fill:#dff3f2,stroke:#278b86,color:#153d3a
    class B ui
    class API api
    class PG,S3,Q storage
    class BG,P,C,G pipeline
    class E,N,O,RIUS model
```

### Data responsibilities

| Component | Responsibility |
|---|---|
| FastAPI | Web UI, HTTP endpoints, upload coordination, chat requests |
| Amazon S3 | Original uploaded document objects |
| PostgreSQL | Document metadata, processing state, audit events, feedback, approvals, conversation messages |
| FastAPI BackgroundTasks function (`process_s3_key`) | In-process download, extraction, chunking, embedding, and indexing; not a separate durable worker service |
| OpenAI embeddings | Convert text chunks and questions into vectors |
| Qdrant Cloud | Store and retrieve vector points |
| LangGraph | Orchestrate guard, retrieval, generation, and validation steps |
| NVIDIA API | Primary answer-generation provider |
| OpenAI API | Answer-generation fallback provider |
| GlassFlow RIUS | Optional tracing; input/output content capture is disabled in the integration |

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 recommended |
| API | FastAPI, Uvicorn |
| Workflow orchestration | LangGraph |
| Primary LLM | NVIDIA Nemotron through the NVIDIA API |
| Fallback LLM | OpenAI GPT-4o mini |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector database | Qdrant Cloud |
| Object storage | Amazon S3 |
| Relational database | PostgreSQL |
| Document parsing | pypdf, python-docx |
| Configuration | pydantic-settings, python-dotenv |
| Observability | Optional GlassFlow RIUS |

## Repository layout

```text
ChanduRAGSearcher/
├── app/
│   ├── static/
│   │   ├── css/
│   │   └── js/
│   ├── templates/
│   ├── aws.py              # S3 client and object operations
│   ├── config.py           # Environment-backed settings
│   ├── db.py               # PostgreSQL connection and audit helpers
│   ├── demo_context.py     # Default demonstration principal
│   ├── graph.py             # LangGraph RAG workflow
│   ├── guardrails.py        # Deterministic input/output checks
│   ├── llm.py               # Embeddings and LLM provider routing
│   ├── main.py              # FastAPI application and endpoints
│   ├── memory.py            # PostgreSQL conversation history
│   ├── observability.py     # Optional RIUS integration
│   └── vector.py            # Qdrant operations and ACL filters
├── infra/
│   └── schema.sql           # PostgreSQL schema and additive migration
├── scripts/
│   └── init_db.py           # Database initialization command
├── test/                    # Automated and service test scripts
├── worker/
│   └── ingest.py            # Document extraction and indexing
├── .env.example
├── .gitignore
└── requirements.txt
```

## Prerequisites

Before running the application, prepare:

1. **Python 3.12** and pip.
2. **PostgreSQL** with a database and user for this application.
3. **Amazon S3** bucket in the AWS region you intend to use.
4. **AWS credentials** with permission to access that bucket.
5. **Qdrant Cloud** cluster and a collection configured for dense vectors.
6. **NVIDIA API key** for Nemotron generation.
7. **OpenAI API key** for embeddings and fallback generation.

The OpenAI key is required even when NVIDIA is the primary chat model because embeddings are generated through the OpenAI embeddings API.

### Qdrant collection requirements

The application expects a single unnamed dense vector configuration with:

- Vector size: `1536`
- Distance: `Cosine`
- Collection name: configured by `QDRANT_COLLECTION`

The application validates the collection and creates keyword payload indexes for `tenant_id`, `owner_sub`, `allowed_groups`, and `document_id` when validating it.

## Configuration

Create a local `.env` file from the example:

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
notepad .env
```

**macOS / Linux**

```bash
cp .env.example .env
${EDITOR:-nano} .env
```

Set the values for your own accounts and infrastructure. Never commit `.env` or real credentials.

### Environment variables

| Variable | Required | Description |
|---|---:|---|
| `APP_NAME` | No | Application display name |
| `APP_ENV` | No | Runtime environment label |
| `NVIDIA_API_KEY` | Yes | NVIDIA API credential |
| `NVIDIA_BASE_URL` | No | Defaults to `https://integrate.api.nvidia.com/v1` |
| `NVIDIA_CHAT_MODEL` | No | Defaults to `nvidia/nemotron-3.5-lightning-30b-a3b` |
| `NVIDIA_TIMEOUT` | No | NVIDIA request timeout in seconds |
| `OPENAI_API_KEY` | Yes | OpenAI credential for embeddings and fallback chat |
| `OPENAI_CHAT_MODEL` | No | Defaults to `gpt-4o-mini` |
| `OPENAI_TIMEOUT` | No | OpenAI request timeout in seconds |
| `EMBEDDING_PROVIDER` | No | Defaults to `openai` |
| `OPENAI_EMBEDDING_MODEL` | No | Defaults to `text-embedding-3-small` |
| `EMBED_DIM` | No | Must match the Qdrant collection; defaults to `1536` |
| `VECTOR_DB` | No | Defaults to `qdrant` |
| `QDRANT_URL` | Yes | Qdrant Cloud cluster URL |
| `QDRANT_API_KEY` | Yes | Qdrant API key |
| `QDRANT_COLLECTION` | No | Defaults to `chanduragsearcher` |
| `QDRANT_DISTANCE` | No | Defaults to `Cosine` |
| `STORAGE_PROVIDER` | No | Defaults to `s3` |
| `AWS_REGION` | No | Defaults to `ap-southeast-2` |
| `AWS_S3_BUCKET` | Yes | S3 bucket name |
| `AWS_S3_PREFIX` | No | Configured object prefix; defaults to `chanduragsearcher/documents/` |
| `AWS_PROFILE` | No | Optional local AWS CLI profile name |
| `DATABASE_URL` | Yes | PostgreSQL connection URL |
| `MAX_UPLOAD_BYTES` | No | Maximum document size; defaults to 100 MiB |
| `MIN_RELEVANCE` | No | Minimum Qdrant similarity score; defaults to `0.25` |
| `HITL_ENABLED` | No | Enables approval-record creation for selected request phrases |
| `MEMORY_TURNS` | No | Recent conversation turns retained for context; defaults to `6` |
| `RIUS_API_KEY` | No | Optional GlassFlow RIUS key |
| `RIUS_SERVICE_NAME` | No | RIUS service name |
| `RIUS_DISABLED` | No | Set `true` to disable RIUS |
| `RIUS_CAPTURE_CONTENT` | No | Content capture setting; integration initializes RIUS with content capture disabled |

The configuration loader ignores unknown environment variables. Use the defaults in `app/config.py` as the source of truth.

### AWS credentials

The application uses the standard Boto3 credential chain. For local development, configure an AWS CLI profile:

```bash
aws configure --profile chanduragsearcher
```

Then set:

```dotenv
AWS_PROFILE=chanduragsearcher
AWS_REGION=ap-southeast-2
AWS_S3_BUCKET=your-bucket-name
```

Alternatively, use an IAM role in an AWS-hosted environment. Grant only the S3 permissions required for the configured bucket and object paths. Do not put AWS access keys in source code.

## Database setup

Create a PostgreSQL database, for example:

```sql
CREATE DATABASE chanduragsearcher;
```

Set the connection URL in `.env`:

```dotenv
DATABASE_URL=postgresql://postgres:YOUR_PASSWORD@localhost:5432/chanduragsearcher
```

Install the dependencies, then initialize the schema from the repository root:

```bash
python -m scripts.init_db
```

The initializer loads `.env`, executes `infra/schema.sql` transactionally, and verifies the required tables:

- `documents`
- `feedback`
- `audit_events`
- `approvals`
- `chat_messages`

The schema uses `CREATE TABLE IF NOT EXISTS` and additive `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` statements. The initializer is designed to be rerunnable and does not drop existing tables.

## Run locally

### 1. Get the source

```bash
git clone https://github.com/chanduchowdary8978/ChanduRAGSearcher.git
cd ChanduRAGSearcher
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, use the virtual environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure services

Create and fill in `.env` as described in [Configuration](#configuration). Ensure PostgreSQL, S3, Qdrant Cloud, NVIDIA, and OpenAI credentials are reachable and valid.

### 5. Initialize PostgreSQL

```bash
python -m scripts.init_db
```

### 6. Start the API

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:

- Web interface: http://127.0.0.1:8000/
- API documentation: http://127.0.0.1:8000/api/docs
- Liveness: http://127.0.0.1:8000/health/live
- Readiness: http://127.0.0.1:8000/health/ready

Use `--host 0.0.0.0` only when you intentionally need network access and have configured appropriate network and application security.

## Using the application

1. Open the web interface.
2. Upload a supported document: PDF, DOCX, TXT, or MD.
3. The browser requests a presigned S3 upload URL from the API.
4. The browser uploads the document directly to S3.
5. The client calls the upload-completion endpoint.
6. The backend verifies that the S3 object exists and starts ingestion.
7. The worker extracts text, chunks it, generates embeddings, and indexes the chunks in Qdrant.
8. Once the document status becomes `ready`, ask questions in the chat interface.
9. Review the returned source references and provide feedback where appropriate.

The application stores document metadata and progress in PostgreSQL. Original files remain in S3; vector representations and chunk payloads are stored in Qdrant.

## HTTP API

Interactive request and response schemas are available at `/api/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health/live` | Process liveness |
| GET | `/health/ready` | PostgreSQL readiness |
| POST | `/api/documents/uploads` | Create document metadata and return a presigned S3 upload URL |
| POST | `/api/documents/complete` | Verify uploaded object and start ingestion |
| GET | `/api/documents` | List documents visible to the current principal |
| POST | `/api/chat` | Run the LangGraph retrieval and answer workflow |
| GET | `/api/conversations/{conversation_id}/messages` | Retrieve persisted conversation messages |
| POST | `/api/feedback` | Save feedback |
| GET | `/api/admin/metrics` | Read tenant-level document and feedback metrics |
| GET | `/api/approvals` | List approval records |
| POST | `/api/approvals/{approval_id}/decision` | Record an approval or rejection decision |
| GET | `/api/admin/guardrails` | Read guardrail event counts |

### Example: create an upload

```bash
curl -X POST http://127.0.0.1:8000/api/documents/uploads \
  -H "Content-Type: application/json" \
  -d '{"filename":"research-paper.pdf"}'
```

The response contains a `document_id`, a short-lived `upload_url`, and the required upload headers. Upload the file bytes to that URL using HTTP PUT, then call the completion endpoint with the returned document ID:

```bash
curl -X POST http://127.0.0.1:8000/api/documents/complete \
  -H "Content-Type: application/json" \
  -d '{"document_id":"YOUR_DOCUMENT_UUID"}'
```

### Example: ask a question

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"Summarize the main findings in my uploaded document."}'
```

Pass the returned `conversation_id` in subsequent chat requests to continue the same conversation.

## Document ingestion lifecycle

The worker currently processes one S3 object per ingestion task:

1. Claims the matching PostgreSQL document record.
2. Downloads the S3 object and enforces the configured size limit.
3. Checks the PDF file signature for PDF uploads.
4. Extracts text from the supported format.
5. Splits extracted text into chunks of 1,200 characters with 180 characters of overlap.
6. Generates a 1,536-dimensional embedding for each chunk.
7. Upserts vectors into Qdrant in batches of up to 50 points.
8. Marks the document as `ready` after indexing completes.

Document status values include `pending`, `processing`, `ready`, and `failed`. The worker also records stages such as extraction, chunking, embedding, indexing, and completion.

### Parser notes

- **PDF:** extracts text page by page. Scanned/image-only PDFs require OCR, which is not currently implemented.
- **DOCX:** extracts paragraphs and table rows in document order.
- **TXT / Markdown:** decodes the file as UTF-8.
- **Other formats:** rejected.

## Access-control model

The retrieval layer attaches tenant metadata to Qdrant points and applies a filter requiring the matching tenant plus either:

- an intersection between the principal's groups and the document's `allowed_groups`, or
- a matching `owner_sub`.

This is a retrieval-layer filtering mechanism. It should not be interpreted as a complete production identity and authorization system.

**Important deployment limitation:** the current `app/demo_context.py` returns a fixed demonstration principal (`ChanduWorkspace`, `ChanduOnly`, group `workspace`, administrator enabled). The repository does not currently implement user login, session management, or a production identity provider. Do not expose this demo application to untrusted users or deploy it as a multi-user production service without replacing the demo principal with real authentication and authorization.

The deterministic guardrails are defense-in-depth checks, not a substitute for authentication, authorization, or a managed security policy engine.

## Tests

Install the project dependencies, then run the test suite from the repository root:

```bash
python -m pytest -q
```

Some integration tests require a dedicated test PostgreSQL database. Configure the test database URL as expected by the test configuration before running those tests. Never point destructive test setup at a production database.

External service checks for AWS, Qdrant, and model providers require valid credentials and may incur usage charges. Keep service tests isolated from production data.

## Operational notes and limitations

- The application uses external paid services: OpenAI embeddings and fallback generation, NVIDIA generation, AWS S3, and Qdrant Cloud.
- The current ingestion task is launched as a FastAPI `BackgroundTasks` function inside the API process. It is not a separate worker service or a durable external job queue such as SQS, Celery, or a managed task queue. A process restart can interrupt an in-flight task; production-grade durable ingestion requires a persistent queue and independently managed workers.
- OCR, image extraction, and multimodal document parsing are not implemented.
- The configured relevance threshold is a simple score cutoff; retrieval quality depends on document structure, chunking, embedding behavior, and the selected threshold.
- The LLM is instructed to answer from retrieved evidence and cite source markers, but generated citations and factual grounding still require evaluation. Treat outputs as assisted retrieval, not guaranteed truth.
- The approval workflow stores and updates decision records only. It does not execute the requested action after approval.
- The demo principal is not production authentication. Replace it before deployment.
- Configure S3 bucket permissions, encryption, lifecycle policies, backups, PostgreSQL network access, Qdrant access, secret management, rate limiting, and TLS for any hosted deployment.
- RIUS tracing is optional. The integration configures content capture off; if RIUS is not configured or is disabled, the app continues without it.

## Troubleshooting

| Symptom | Checks |
|---|---|
| `DATABASE_URL is missing` | Confirm `.env` exists in the project root and contains a valid PostgreSQL URL. |
| Database readiness returns 503 | Check PostgreSQL service status, host, port, credentials, database name, and network access. Run `python -m scripts.init_db`. |
| `QDRANT_URL is missing` or `QDRANT_API_KEY is missing` | Check the Qdrant Cloud URL and API key in `.env`. |
| Qdrant collection validation fails | Confirm the collection exists, uses one unnamed dense vector, has 1,536 dimensions, and uses cosine distance. |
| NVIDIA request fails | Check the NVIDIA key, base URL, model identifier, account availability, and timeout. The application attempts OpenAI fallback. |
| OpenAI embedding fails | Check `OPENAI_API_KEY`, project billing/limits, and embedding model availability. Embeddings require OpenAI even if Nemotron handles chat. |
| S3 upload initialization fails | Check bucket name, region, AWS credential chain/profile, IAM permissions, and bucket CORS for the browser origin. |
| Upload completion returns 409 | Confirm the browser PUT to the presigned S3 URL completed successfully before calling the completion endpoint. |
| Document ingestion fails | Inspect the document's `error_message` and server logs. Confirm file type, size, extractable text, AWS access, OpenAI embeddings, and Qdrant availability. |
| Scanned PDF has no extracted text | OCR is not implemented; use a text-based PDF or add an OCR stage. |
| Chat returns no supporting evidence | Confirm the document is `ready`, the question relates to its content, ACL metadata permits access, and the relevance threshold is appropriate. |

## Contributing

Issues and focused pull requests are welcome. For changes involving ingestion, retrieval, access control, or provider routing, include tests and document any new environment variables or infrastructure requirements.

When reporting a bug, include the relevant endpoint, expected behavior, actual behavior, and a sanitized log excerpt. Never include API keys, database passwords, presigned URLs, or private document contents.

## License

No license file is currently included in this repository. Unless a license is added, the source is not granted an open-source license by default. Add a license before inviting reuse or redistribution.

---

**ChanduRAGSearcher** — document ingestion, retrieval, and grounded question answering across a cloud-backed knowledge workspace.

---

## Operational scope and known limitations

This repository is an engineering prototype, not a production-ready multi-tenant document platform. Ingestion is scheduled through FastAPI `BackgroundTasks` in the application process; it is not a durable queue or independently supervised worker. A process restart can interrupt an in-flight ingestion task. For production use, move ingestion to a durable queue/worker system, add retry and idempotency policies, and monitor queue age and failed jobs.

Tenant, owner, and group filters are applied in the retrieval path, but this should not be treated as a complete security certification. Review every API route, object-storage authorization path, identity source, and database query before exposing the service to untrusted users. The default demonstration principal is for local demonstration only. Human-review records record an approval decision; they do not execute the requested action.

The configured NVIDIA-to-OpenAI generation fallback does not remove the OpenAI dependency: embeddings are generated through OpenAI in the current implementation. Keep credentials in local environment configuration, never in source control.
