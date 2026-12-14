
import io
import logging
import uuid

from pathlib import Path
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn
from pypdf import PdfReader

from app.aws import get_s3_client
from app.llm import embed
from app.vector import upsert
from app.config import Configsettings
from app.db import connection, audit
from app.observability import trace


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

log = logging.getLogger("chanduragsearcher.worker")


# Stable IDs: same document version + chunk gets the same UUID.
def point_id(document_id, version, chunk_index):
    value = f"{document_id}:{version}:{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, value))


def parse(blob: bytes, suffix: str):
    """Extract text from supported document formats."""

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(blob))

        return [
            (i + 1, page.extract_text() or "")
            for i, page in enumerate(reader.pages)
        ]

    if suffix == ".docx":
        doc = Document(io.BytesIO(blob))
        elements = []

        for child in doc.element.body.iterchildren():
            if child.tag == qn("w:p"):
                paragraph = Paragraph(child, doc)
                if paragraph.text.strip():
                    elements.append(paragraph.text.strip())

            elif child.tag == qn("w:tbl"):
                table = Table(child, doc)
                for row in table.rows:
                    cells = [
                        cell.text.strip().replace("\n", " / ")
                        for cell in row.cells
                    ]
                    if any(cells):
                        elements.append(" | ".join(cells))

        return [(1, "\n".join(elements))]


    if suffix in (".txt", ".md"):
        return [(1, blob.decode("utf-8"))]

    raise ValueError(f"Unsupported document format: {suffix}")


def chunks(text, size=1200, overlap=180):
    """Split text into overlapping chunks."""

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid chunk size or overlap")

    text = " ".join(text.split())

    pos = 0

    while pos < len(text):
        yield text[pos:pos + size]

        if pos + size >= len(text):
            break

        pos += size - overlap


def progress(doc_id, stage, done=None, total=None):
    with connection() as conn:
        conn.execute(
            """
            UPDATE documents
            SET stage = %s,
                progress_done = COALESCE(%s, progress_done),
                progress_total = COALESCE(%s, progress_total),
                updated_at = now()
            WHERE id = %s
            """,
            (stage, done, total, doc_id),
        )




@trace("process_s3_key")
def process_s3_key(key: str):
    """Download, parse, embed and index one S3 document."""

    s = Configsettings

    # Claim document for processing.
    with connection() as conn:
        doc = conn.execute(
            """
            SELECT *
            FROM documents
            WHERE s3_key = %s
            FOR UPDATE
            """,
            (key,),
        ).fetchone()

        if not doc or doc["status"] == "ready":
            return

        if doc["status"] not in ("pending", "failed"):
            return

        conn.execute(
            "UPDATE documents SET status = 'processing', stage = 'extracting', error_message = NULL, updated_at = now() WHERE id = %s",
            (doc["id"],),
        )

    try:
        suffix = Path(key).suffix.lower()

        if suffix not in (".pdf", ".docx", ".txt", ".md"):
            raise ValueError(f"Unsupported file type: {suffix}")

        # Download from S3.
        obj = get_s3_client().get_object(
            Bucket=s.aws_s3_bucket,
            Key=key,
        )

        if obj["ContentLength"] > s.max_upload_bytes:
            raise ValueError("Upload too large")

        body = obj["Body"]
        try:
            blob = body.read(s.max_upload_bytes + 1)
        finally:
            close = getattr(body, "close", None)
            if callable(close):
                close()

        if len(blob) > s.max_upload_bytes:
            raise ValueError("Upload too large")

        if suffix == ".pdf" and not blob.startswith(b"%PDF"):
            raise ValueError("Invalid PDF file")

        # Extract text and create chunks.
        pages = parse(blob, suffix)

        progress(doc["id"], "chunking")
        parts = [
            (page, part)
            for page, text in pages
            for part in chunks(text)
        ]

        if not parts:
            raise ValueError(
                "No extractable text. Scanned PDFs need OCR."
            )

        # Generate Qdrant points.
        points = []

        for i, (page, part) in enumerate(parts):

            progress(doc["id"], "embedding", i, len(parts))
            vector = embed(part)

            points.append({
                "id": point_id(
                    doc["id"],
                    doc["current_version"],
                    i,
                ),

                "vector": vector,

                "payload": {
                    "document_id": str(doc["id"]),
                    "document_version": doc["current_version"],
                    "chunk_index": i,
                    "title": doc["title"],
                    "page": page,
                    "text": part,
                    "owner_sub": doc["owner_sub"],
                    "allowed_groups": doc["allowed_groups"],
                },
            })

        # Upload points in batches.
        for i in range(0, len(points), 50):
            progress(doc["id"], "indexing", i, len(points))
            upsert(
                doc["tenant_id"],
                points[i:i + 50],
            )

        # Update PostgreSQL only after successful indexing.
        with connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = 'ready',
                    stage = 'completed',
                    chunk_count = %s,
                    progress_done = %s,
                    progress_total = %s,
                    updated_at = now()
                WHERE id = %s
                """,
                (len(points), len(points), len(points), doc["id"]),
            )

            audit(
                conn,
                doc["owner_sub"],
                doc["tenant_id"],
                "ingest_ready",
                {
                    "document_id": str(doc["id"]),
                    "chunks": len(points),
                },
            )

        log.info(
            "Ingested document %s chunks=%d",
            doc["id"],
            len(points),
        )

    except Exception as exc:
        log.exception("Ingestion failed for key %s", key)

        with connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = 'failed', error_message = %s, updated_at = now()
                WHERE id = %s
                """,
                (str(exc) if isinstance(exc, ValueError) else
                 f"{type(exc).__name__} during ingestion. See server log.", doc["id"]),
            )

        raise

