
from qdrant_client import QdrantClient, models
from app.config import Configsettings


def main():
    settings = Configsettings

    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=20,
    )

    name = settings.qdrant_collection

    if client.collection_exists(name):
        print(f"[INFO] Collection '{name}' already exists.")
        return

    client.create_collection(
        collection_name=name,
        vectors_config=models.VectorParams(
            size=settings.embed_dim,
            distance=models.Distance.COSINE,
        ),
    )

    print(f"[SUCCESS] Created collection: {name}")
    print(f"Vector dimensions: {settings.embed_dim}")
    print("Distance: Cosine")

    client.close()


if __name__ == "__main__":
    main()
