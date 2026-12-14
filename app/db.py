
"""PostgreSQL database operations for ChanduRAGSearcher."""

import logging
from contextlib import contextmanager
from typing import Any, Iterator
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.config import Configsettings


log = logging.getLogger(__name__)


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    """
    Provide a PostgreSQL connection.

    Automatically commits successful transactions
    and rolls back failed transactions.
    """

    database_url = Configsettings.database_url

    if not database_url:
        raise RuntimeError("DATABASE_URL is missing from .env")

    with psycopg.connect(
        database_url,
        row_factory=dict_row,
        connect_timeout=10,
        application_name="chanduragsearcher",
    ) as conn:
        yield conn


# --------------------------------------------------
# AUDIT LOGGING
# --------------------------------------------------

def audit(
    conn: psycopg.Connection,
    actor: str,
    tenant: str,
    action: str,
    detail: dict[str, Any] | None = None,
) -> None:
    """Insert an audit event into PostgreSQL."""

    if not actor:
        raise ValueError("Audit actor is required.")

    if not tenant:
        raise ValueError("Audit tenant is required.")

    if not action:
        raise ValueError("Audit action is required.")

    conn.execute(
        """
        INSERT INTO audit_events
            (actor, tenant_id, action, detail)
        VALUES (%s, %s, %s, %s)
        """,
        (
            actor,
            tenant,
            action,
            Jsonb(detail or {}),
        ),
    )


# --------------------------------------------------
# DOCUMENT OPERATIONS
# --------------------------------------------------

def get_document_by_s3_key(
    conn: psycopg.Connection,
    s3_key: str,
):
    """Retrieve a document using its S3 object key."""

    return conn.execute(
        """
        SELECT *
        FROM documents
        WHERE s3_key = %s
        """,
        (s3_key,),
    ).fetchone()


def update_document_status(
    conn: psycopg.Connection,
    document_id: UUID,
    status: str,
) -> None:
    """Update document processing status."""

    allowed_statuses = {
        "pending",
        "processing",
        "ready",
        "failed",
    }

    if status not in allowed_statuses:
        raise ValueError(f"Invalid document status: {status}")

    result = conn.execute(
        """
        UPDATE documents
        SET status = %s
        WHERE id = %s
        """,
        (status, document_id),
    )

    if result.rowcount == 0:
        raise ValueError(f"Document not found: {document_id}")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

def health_check() -> bool:
    """Check PostgreSQL connectivity."""

    with connection() as conn:
        conn.execute("SELECT 1")

    return True
