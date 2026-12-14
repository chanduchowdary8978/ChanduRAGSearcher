
"""FastAPI application for ChanduRAGSearcher."""

import logging
import re
import uuid

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import (
    FastAPI,
    Depends,
    HTTPException,
    Request,
    BackgroundTasks,
)
import psycopg
import openai
from qdrant_client.http.exceptions import UnexpectedResponse, ResponseHandlingException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from pydantic import BaseModel, Field

from app.config import Configsettings
from app.observability import initialize


# Initialize observability before importing instrumented modules.
initialize()


from app.demo_context import principal, Principal
from app.aws import get_s3_client, object_exists
from app.db import connection, audit, health_check
from app.graph import chat
from app.guardrails import classify_input
from app.memory import history, save_turn, list_messages
from worker.ingest import process_s3_key


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

log = logging.getLogger("chanduragsearcher.api")


# --------------------------------------------------
# APPLICATION SETUP
# --------------------------------------------------

BASE = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""

    log.info("Starting ChanduRAGSearcher")

    yield

    log.info("Shutting down ChanduRAGSearcher")


app = FastAPI(
    title="ChanduRAGSearcher",
    description="Privacy-conscious enterprise RAG application",
    version="1.0.0",
    docs_url="/api/docs",
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=BASE / "static"),
    name="static",
)

templates = Jinja2Templates(
    directory=BASE / "templates",
)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class Upload(BaseModel):
    filename: str = Field(
        min_length=1,
        max_length=180,
    )


class Ask(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000,
    )

    conversation_id: uuid.UUID | None = None


class CompleteUpload(BaseModel):
    document_id: uuid.UUID


class Feedback(BaseModel):
    document_id: uuid.UUID | None = None

    rating: int = Field(
        ge=-1,
        le=1,
    )

    note: str = Field(
        default="",
        max_length=500,
    )


class ApprovalDecision(BaseModel):
    approve: bool


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "region": Configsettings.aws_region,
            "mode": Configsettings.app_env,
        },
    )


# --------------------------------------------------
# HEALTH CHECKS
# --------------------------------------------------

@app.get("/health/live")
def live():
    """Application liveness check."""

    return {
        "status": "alive",
        "application": "ChanduRAGSearcher",
    }


@app.get("/health/ready")
def ready():
    """Check PostgreSQL readiness."""

    try:
        health_check()

        return {
            "status": "ready",
            "database": "connected",
        }

    except Exception as exc:
        log.exception("Database readiness check failed")

        raise HTTPException(
            status_code=503,
            detail="Database unavailable",
        ) from exc


# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------

@app.post("/api/documents/uploads")
def create_upload(
    body: Upload,
    p: Principal = Depends(principal),
):
    """Create document metadata and generate a presigned S3 URL."""

    suffix = Path(body.filename).suffix.lower()

    if suffix not in {".pdf", ".docx", ".txt", ".md"}:
        raise HTTPException(
            status_code=400,
            detail="Allowed types: PDF, DOCX, TXT, MD",
        )

    document_id = uuid.uuid4()

    key = (
        f"tenants/{p.tenant}/incoming/"
        f"{document_id}/v1{suffix}"
    )

    try:
        with connection() as conn:
            conn.execute(
                """
                INSERT INTO documents(
                    id,
                    tenant_id,
                    title,
                    owner_sub,
                    allowed_groups,
                    s3_key,
                    status,
                    current_version
                )
                VALUES (%s, %s, %s, %s, %s, %s, 'pending', 1)
                """,
                (
                    document_id,
                    p.tenant,
                    body.filename,
                    p.subject,
                    list(p.groups),
                    key,
                ),
            )

            audit(
                conn,
                p.subject,
                p.tenant,
                "upload_requested",
                {
                    "document_id": str(document_id),
                },
            )

        upload_url = get_s3_client().generate_presigned_url(
            "put_object",
            Params={
                "Bucket": Configsettings.aws_s3_bucket,
                "Key": key,
                "ContentType": "application/octet-stream",
            },
            ExpiresIn=300,
        )

        return {
            "document_id": str(document_id),
            "upload_url": upload_url,
            "headers": {
                "Content-Type": "application/octet-stream",
            },
        }

    except Exception as exc:
        log.exception("Document upload initialization failed")

        raise HTTPException(
            status_code=500,
            detail="Could not initialize document upload",
        ) from exc


# --------------------------------------------------
# COMPLETE UPLOAD AND INGESTION
# --------------------------------------------------

@app.post("/api/documents/complete")
def complete_upload(
    body: CompleteUpload,
    background: BackgroundTasks,
    p: Principal = Depends(principal),
):
    """Verify ownership and trigger document ingestion."""

    with connection() as conn:
        row = conn.execute(
            """
            SELECT s3_key, status
            FROM documents
            WHERE id = %s
              AND tenant_id = %s
              AND owner_sub = %s
            """,
            (
                body.document_id,
                p.tenant,
                p.subject,
            ),
        ).fetchone()

    if not row:
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    if row["status"] == "ready":
        return {"status": "ready"}

    if row["status"] == "processing":
        return {"status": "processing"}

    if row["status"] not in ("pending", "failed"):
        raise HTTPException(
            status_code=409,
            detail="Document cannot be processed in its current state",
        )

    # Verify that the browser/client actually uploaded the object.
    try:
        uploaded_object_exists = object_exists(row["s3_key"])
    except Exception as exc:
        log.exception("S3 object verification failed")

        raise HTTPException(
            status_code=503,
            detail="Could not verify uploaded document in storage",
        ) from exc

    if not uploaded_object_exists:
        raise HTTPException(
            status_code=409,
            detail="Uploaded file was not found in storage. Upload it before completing.",
        )

    # Progress and failures are persisted on the document row by the worker.
    background.add_task(process_s3_key, row["s3_key"])
    return {"status": "processing", "document_id": str(body.document_id)}


# --------------------------------------------------
# DOCUMENT LIST
# --------------------------------------------------

@app.get("/api/documents")
def documents(
    p: Principal = Depends(principal),
):
    """List documents accessible to the authenticated principal."""

    with connection() as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                title,
                status,
                current_version,
                created_at,
                allowed_groups,
                stage, progress_done, progress_total, chunk_count, error_message
            FROM documents
            WHERE tenant_id = %s
              AND (
                  allowed_groups && %s::text[]
                  OR owner_sub = %s
              )
            ORDER BY created_at DESC
            LIMIT 100
            """,
            (
                p.tenant,
                list(p.groups),
                p.subject,
            ),
        ).fetchall()

    return {
        "documents": rows,
    }


# --------------------------------------------------
# CHAT
# --------------------------------------------------

@app.post("/api/chat")
def ask(
    body: Ask,
    p: Principal = Depends(principal),
):
    """Execute the LangGraph RAG workflow."""

    # Input guardrail and audit.
    reason = classify_input(body.question)

    if reason:
        with connection() as conn:
            audit(
                conn,
                p.subject,
                p.tenant,
                "guardrail_input_blocked",
                {
                    "reason": reason,
                },
            )

        raise HTTPException(
            status_code=400,
            detail=f"Input guardrail blocked this request ({reason}).",
        )

    # Human-in-the-loop approval check.
    if Configsettings.hitl_enabled and any(
        re.search(rf"\b{word}\b", body.question, re.I)
        for word in (
            "delete",
            "export",
            "send to",
            "update policy",
        )
    ):
        with connection() as conn:
            row = conn.execute(
                """
                INSERT INTO approvals(
                    tenant_id,
                    requester,
                    question,
                    status
                )
                VALUES (%s, %s, %s, 'pending')
                RETURNING id
                """,
                (
                    p.tenant,
                    p.subject,
                    body.question,
                ),
            ).fetchone()

            audit(
                conn,
                p.subject,
                p.tenant,
                "approval_requested",
                {
                    "id": str(row["id"]),
                },
            )

        return {
            "answer": (
                "This request requires administrator approval "
                "before any action. Open the Approvals tab to review it."
            ),
            "sources": [],
            "status": "pending_approval",
            "approval_id": str(row["id"]),
        }

    conversation_id = body.conversation_id or uuid.uuid4()

    try:
        prior = history(p.tenant, conversation_id)
        result = chat(
            p,
            body.question,
            prior,
        )

        # Persist user question and assistant response.
        save_turn(
            p.tenant,
            conversation_id,
            body.question,
            result["answer"],
        )

    except HTTPException:
        raise
    except Exception as exc:
        log.exception("Chat execution failed")
        if isinstance(exc, psycopg.Error):
            code, msg = 503, "Database error. Run: python -m scripts.init_db"
        elif isinstance(exc, (UnexpectedResponse, ResponseHandlingException)):
            code, msg = 502, "Document search (Qdrant) failed. See server log."
        elif isinstance(exc, openai.OpenAIError):
            code, msg = 502, f"AI provider failed ({type(exc).__name__}). See server log."
        else:
            code, msg = 500, f"Unable to process the question ({type(exc).__name__})."
        raise HTTPException(status_code=code, detail=msg) from exc

    # Audit sensitive-output blocks.
    if result["answer"] == (
        "The response was blocked by the "
        "sensitive-data output guardrail."
    ):
        with connection() as conn:
            audit(
                conn,
                p.subject,
                p.tenant,
                "guardrail_output_blocked",
                {
                    "conversation_id": str(conversation_id),
                },
            )

        result["status"] = "guardrail_blocked"
        result["sources"] = []

    return {
        **result,
        "conversation_id": str(conversation_id),
    }


# --------------------------------------------------
# CONVERSATION MESSAGES
# --------------------------------------------------

@app.get("/api/conversations/{conversation_id}/messages")
def conversation_messages(
    conversation_id: uuid.UUID,
    p: Principal = Depends(principal),
):
    """Retrieve conversation messages."""

    messages = list_messages(
        p.tenant,
        conversation_id,
    )

    return {
        "conversation_id": str(conversation_id),
        "messages": messages,
    }


# --------------------------------------------------
# FEEDBACK
# --------------------------------------------------

@app.post("/api/feedback")
def feedback(
    body: Feedback,
    p: Principal = Depends(principal),
):
    """Store user feedback."""

    with connection() as conn:
        conn.execute(
            """
            INSERT INTO feedback(
                tenant_id,
                actor,
                document_id,
                rating,
                note
            )
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                p.tenant,
                p.subject,
                body.document_id,
                body.rating,
                body.note,
            ),
        )

    return {
        "saved": True,
    }


# --------------------------------------------------
# ADMIN METRICS
# --------------------------------------------------

@app.get("/api/admin/metrics")
def metrics(
    p: Principal = Depends(principal),
):
    """Return tenant-level application metrics."""

    if not p.admin:
        raise HTTPException(
            status_code=403,
            detail="Admin only",
        )

    with connection() as conn:
        docs = conn.execute(
            """
            SELECT status, COUNT(*) AS total
            FROM documents
            WHERE tenant_id = %s
            GROUP BY status
            """,
            (p.tenant,),
        ).fetchall()

        feedback_rows = conn.execute(
            """
            SELECT rating, COUNT(*) AS total
            FROM feedback
            WHERE tenant_id = %s
            GROUP BY rating
            """,
            (p.tenant,),
        ).fetchall()

    return {
        "documents": docs,
        "feedback": feedback_rows,
    }


# --------------------------------------------------
# APPROVALS
# --------------------------------------------------

@app.get("/api/approvals")
def list_approvals(
    p: Principal = Depends(principal),
):
    """List pending and historical approval requests."""

    if not p.admin:
        raise HTTPException(
            status_code=403,
            detail="Admin only",
        )

    with connection() as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                requester,
                question,
                status,
                reviewer,
                created_at,
                reviewed_at
            FROM approvals
            WHERE tenant_id = %s
            ORDER BY created_at DESC
            LIMIT 100
            """,
            (p.tenant,),
        ).fetchall()

    return {
        "approvals": rows,
    }


@app.post("/api/approvals/{approval_id}/decision")
def decide(
    approval_id: uuid.UUID,
    body: ApprovalDecision,
    p: Principal = Depends(principal),
):
    """Record an administrator approval decision."""

    if not p.admin:
        raise HTTPException(
            status_code=403,
            detail="Admin only",
        )

    new_status = "approved" if body.approve else "rejected"

    with connection() as conn:
        row = conn.execute(
            """
            UPDATE approvals
            SET
                status = %s,
                reviewer = %s,
                reviewed_at = NOW()
            WHERE id = %s
              AND tenant_id = %s
              AND status = 'pending'
            RETURNING id
            """,
            (
                new_status,
                p.subject,
                approval_id,
                p.tenant,
            ),
        ).fetchone()

        if not row:
            raise HTTPException(
                status_code=404,
                detail="Pending approval not found",
            )

        audit(
            conn,
            p.subject,
            p.tenant,
            "approval_decided",
            {
                "id": str(approval_id),
                "approved": body.approve,
            },
        )

    # Approval is a decision record only.
    # It never automatically executes a destructive action.
    return {
        "status": new_status,
        "executed": False,
    }


# --------------------------------------------------
# GUARDRAIL METRICS
# --------------------------------------------------

@app.get("/api/admin/guardrails")
def guardrail_metrics(
    p: Principal = Depends(principal),
):
    """Return guardrail event metrics."""

    if not p.admin:
        raise HTTPException(
            status_code=403,
            detail="Admin only",
        )

    with connection() as conn:
        rows = conn.execute(
            """
            SELECT action, COUNT(*) AS total
            FROM audit_events
            WHERE tenant_id = %s
              AND action IN (
                  'guardrail_input_blocked',
                  'guardrail_output_blocked'
              )
            GROUP BY action
            ORDER BY action
            """,
            (p.tenant,),
        ).fetchall()

    return {
        "events": rows,
        "mode": "deterministic_demo",
        "managed_bedrock_guardrails": False,
    }
