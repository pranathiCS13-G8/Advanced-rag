from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")

records, next_page = client.scroll(
    collection_name="pdf_chunks",
    limit=2,
    with_payload=True,
    with_vectors=False
)

for record in records:
    print("\nID:", record.id)
    print("Payload:", record.payload)