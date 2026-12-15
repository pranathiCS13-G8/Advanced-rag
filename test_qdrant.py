from qdrant_client import QdrantClient

client = QdrantClient(
    url="http://localhost:6333"
)

print("Qdrant Connected Successfully!")

print("Collections:")
print(client.get_collections())