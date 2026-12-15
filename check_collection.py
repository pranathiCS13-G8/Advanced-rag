from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")

count = client.count(
    collection_name="pdf_chunks",
    exact=True
)

print("Total PDF Chunks:", count.count)