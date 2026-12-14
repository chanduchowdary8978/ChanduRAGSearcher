
"""Conversation memory management for ChanduRAGSearcher."""

import logging
import uuid

from app.db import connection
from app.config import Configsettings


log = logging.getLogger(__name__)


# --------------------------------------------------
# CONVERSATION HISTORY
# --------------------------------------------------

def history(
    tenant: str,
    conversation_id: uuid.UUID,
) -> list[dict]:
    """Retrieve recent conversation history in chronological order."""

    if not tenant:
        raise ValueError("Tenant ID is required.")

    with connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM (
                SELECT id, role, content, created_at
                FROM chat_messages
                WHERE tenant_id = %s
                  AND conversation_id = %s
                ORDER BY id DESC
                LIMIT %s
            ) recent
            ORDER BY id ASC
            """,
            (
                tenant,
                conversation_id,
                Configsettings.memory_turns * 2,
            ),
        ).fetchall()

    return [
        {
            "role": row["role"],
            "content": row["content"],
        }
        for row in rows
    ]


# --------------------------------------------------
# SAVE CONVERSATION TURN
# --------------------------------------------------

def save_turn(
    tenant: str,
    conversation_id: uuid.UUID,
    question: str,
    response: str,
) -> None:
    """Save a user question and assistant response atomically."""

    if not tenant:
        raise ValueError("Tenant ID is required.")

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not response or not response.strip():
        raise ValueError("Response cannot be empty.")

    with connection() as conn:
        conn.execute(
            """
            INSERT INTO chat_messages
                (tenant_id, conversation_id, role, content)
            VALUES
                (%s, %s, 'user', %s),
                (%s, %s, 'assistant', %s)
            """,
            (
                tenant,
                conversation_id,
                question,
                tenant,
                conversation_id,
                response,
            ),
        )

    log.info("Conversation turn saved")


# --------------------------------------------------
# LIST CONVERSATION MESSAGES
# --------------------------------------------------

def list_messages(
    tenant: str,
    conversation_id: uuid.UUID,
) -> list[dict]:
    """Retrieve conversation messages for display."""

    if not tenant:
        raise ValueError("Tenant ID is required.")

    with connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content, created_at
            FROM chat_messages
            WHERE tenant_id = %s
              AND conversation_id = %s
            ORDER BY id ASC
            LIMIT 100
            """,
            (
                tenant,
                conversation_id,
            ),
        ).fetchall()

    return rows
