
"""Qdrant vector operations for ChanduRAGSearcher."""

import logging
from functools import lru_cache

from qdrant_client import QdrantClient, models

from app.config import Configsettings
from app.observability import trace


log = logging.getLogger(__name__)


# --------------------------------------------------
# QDRANT CLIENT
# --------------------------------------------------

@lru_cache(maxsize=1)
def client():
    """Return a reusable Qdrant Cloud client."""

    s = Configsettings

    if not s.qdrant_url:
        raise RuntimeError("QDRANT_URL is missing from .env")

    if not s.qdrant_api_key:
        raise RuntimeError("QDRANT_API_KEY is missing from .env")

    return QdrantClient(
        url=s.qdrant_url,
        api_key=s.qdrant_api_key,
        timeout=30,
    )


# --------------------------------------------------
# COLLECTION VALIDATION
# --------------------------------------------------

@lru_cache(maxsize=1)
def collection():
    """Validate the existing Qdrant collection."""

    s = Configsettings
    qdrant = client()

    if not qdrant.collection_exists(s.qdrant_collection):
        raise RuntimeError(
            f"Qdrant collection '{s.qdrant_collection}' "
            "does not exist. Create it through an explicit setup step."
        )

    info = qdrant.get_collection(s.qdrant_collection)
    vectors = info.config.params.vectors

    if not isinstance(vectors, models.VectorParams):
        raise ValueError(
            "Expected a single unnamed dense vector configuration."
        )

    if vectors.size != s.embed_dim:
        raise ValueError(
            f"Collection dimension={vectors.size}, "
            f"expected={s.embed_dim}."
        )

    if vectors.distance != models.Distance.COSINE:
        raise ValueError(
            f"Expected cosine distance, got={vectors.distance}."
        )

    # Qdrant Cloud rejects filtered queries on unindexed payload fields.
    for field in ("tenant_id", "owner_sub", "allowed_groups", "document_id"):
        qdrant.create_payload_index(s.qdrant_collection, field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD, wait=True)
    log.info(
        "Qdrant collection validated: %s | dimension=%d | distance=cosine",
        s.qdrant_collection,
        s.embed_dim,
    )

    return s.qdrant_collection


# --------------------------------------------------
# ACCESS CONTROL
# --------------------------------------------------

def tenant_filter(tenant, groups, owner):
    """
    Enforce tenant isolation and document-level ACL.

    Access is allowed when:
        allowed_groups intersects user groups
        OR owner_sub matches user owner ID.
    """

    group_condition = models.FieldCondition(
        key="allowed_groups",
        match=models.MatchAny(any=list(groups)),
    )

    owner_condition = models.FieldCondition(
        key="owner_sub",
        match=models.MatchValue(value=owner),
    )

    return models.Filter(
        must=[
            models.FieldCondition(
                key="tenant_id",
                match=models.MatchValue(value=tenant),
            ),
            models.Filter(should=[group_condition, owner_condition]),
        ],
    )


# --------------------------------------------------
# UPSERT
# --------------------------------------------------

@trace("qdrant_upsert")
def upsert(tenant, records):
    """Insert or update vector records in Qdrant."""

    if not records:
        return None

    name = collection()
    points = []

    for record in records:

        if "id" not in record or "vector" not in record:
            raise ValueError("Each record requires id and vector.")

        payload = {
            **(record.get("payload") or {}),
            "tenant_id": tenant,
        }

        points.append(
            models.PointStruct(
                id=record["id"],
                vector=record["vector"],
                payload=payload,
            )
        )

    return client().upsert(
        collection_name=name,
        points=points,
        wait=True,
    )


# --------------------------------------------------
# VECTOR SEARCH
# --------------------------------------------------

@trace("qdrant_search")
def search(tenant, vector, groups, owner, limit=5):
    """Search vectors with tenant isolation and ACL filtering."""

    if not tenant:
        raise ValueError("Tenant ID is required.")

    if not owner:
        raise ValueError("Owner ID is required.")

    if not vector or len(vector) != Configsettings.embed_dim:
        raise ValueError(
            f"Expected a vector of dimension {Configsettings.embed_dim}."
        )

    if limit <= 0:
        raise ValueError("Search limit must be greater than zero.")

    result = client().query_points(
        collection_name=collection(),
        query=vector,
        query_filter=tenant_filter(tenant, groups, owner),
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    return [
        {
            "id": str(point.id),
            "score": point.score,
            "metadata": point.payload or {},
        }
        for point in result.points
    ]


# --------------------------------------------------
# DOCUMENT DELETION
# --------------------------------------------------

@trace("qdrant_delete_document")
def delete_document(tenant, ids):
    """Delete document vectors only within the specified tenant."""

    if not tenant:
        raise ValueError("Tenant ID is required.")

    if not ids:
        return None

    return client().delete(
        collection_name=collection(),
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="tenant_id",
                        match=models.MatchValue(value=tenant),
                    ),
                    models.HasIdCondition(
                        has_id=ids,
                    ),
                ]
            )
        ),
        wait=True,
    )


def sample(tenant, groups, owner, limit=24, per_doc=4):
    """Representative chunks per document, for whole-library questions."""
    points, _ = client().scroll(collection_name=collection(),
        scroll_filter=tenant_filter(tenant, groups, owner), limit=1000, with_payload=True)
    seen, out = {}, []
    for p in sorted(points, key=lambda p: p.payload.get("chunk_index", 0)):
        doc = p.payload.get("document_id")
        if seen.get(doc, 0) < per_doc:
            seen[doc] = seen.get(doc, 0) + 1
            out.append({"id": str(p.id), "score": 1.0, "metadata": p.payload})
    return out[:limit]
