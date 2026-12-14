
from qdrant_client import QdrantClient
from app.config import Configsettings


def main():
    settings = Configsettings

    print("========== QDRANT CONNECTION TEST ==========")

    if not settings.qdrant_url or not settings.qdrant_api_key:
        raise ValueError("QDRANT_URL or QDRANT_API_KEY is missing in .env")

    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=20,
    )

    # 1. Verify server connectivity
    collections = client.get_collections()
    print("[PASS] Qdrant Cloud connection successful")

    # 2. List collections
    collection_names = [c.name for c in collections.collections]
    print("\nAvailable collections:", collection_names)

    collection_name = settings.qdrant_collection

    # 3. Verify configured collection
    if collection_name not in collection_names:
        print(f"\n[FAIL] Collection '{collection_name}' does not exist.")
        return

    print(f"\n[PASS] Collection '{collection_name}' exists")

    # 4. Inspect collection configuration
    info = client.get_collection(collection_name)
    vectors = info.config.params.vectors

    print("\n========== VECTOR CONFIGURATION ==========")

    if isinstance(vectors, dict):
        dimensions = {}

        for vector_name, vector_config in vectors.items():
            dimensions[vector_name] = vector_config.size
            print(f"{vector_name}: {vector_config.size} dimensions")

        dimension_match = settings.embed_dim in dimensions.values()

    else:
        print("Vector dimensions:", vectors.size)
        print("Distance metric:", vectors.distance)
        dimension_match = vectors.size == settings.embed_dim

    if dimension_match:
        print(f"\n[PASS] Embedding dimension matches: {settings.embed_dim}")
    else:
        print(f"\n[FAIL] Expected embedding dimension: {settings.embed_dim}")

    # 5. Basic collection statistics
    print("\n========== COLLECTION STATISTICS ==========")
    print("Points:", info.points_count)
    print("Indexed vectors:", info.indexed_vectors_count)
    print("Status:", info.status)

    print("\n========== TEST COMPLETED ==========")

    client.close()


if __name__ == "__main__":
    main()
