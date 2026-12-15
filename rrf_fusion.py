
from collections import defaultdict
from qdrant_client import QdrantClient
from fastembed import TextEmbedding
from langchain_core.documents import Document
from multiqury import generate_multi_queries


# Connect to existing Qdrant
client = QdrantClient(url="http://localhost:6333")

# Same embedding model used for existing PDF vectors
embedding_model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Simple Qdrant store with similarity_search
class QdrantStore:

    def similarity_search(self, query, k=4):

        query_vector = list(
            embedding_model.embed([query])
        )[0].tolist()

        response = client.query_points(
            collection_name="pdf_chunks",
            query=query_vector,
            limit=k,
            with_payload=True
        )

        documents = []

        for point in response.points:
            payload = point.payload or {}

            doc = Document(
                page_content=payload.get("page_content", ""),
                metadata=payload.get("metadata", {})
            )

            documents.append(doc)

        return documents


# Your RRF function
def retrieve_rag_fusion(
    store,
    question,
    k=4,
    rrf_k=60,
    n_variants=3
):

    all_queries = generate_multi_queries(
        question,
        n=n_variants
    )

    rrf_scores = defaultdict(float)
    doc_by_key = {}

    for q in all_queries:

        ranked_docs = store.similarity_search(
            q,
            k=k * 2
        )

        for rank, doc in enumerate(ranked_docs, start=1):

            key = (
                doc.metadata.get("page"),
                doc.page_content
            )

            doc_by_key[key] = doc

            rrf_scores[key] += 1.0 / (rrf_k + rank)

    fused = sorted(
        doc_by_key.keys(),
        key=lambda key: rrf_scores[key],
        reverse=True
    )[:k]

    return [
        (doc_by_key[key], rrf_scores[key])
        for key in fused
    ], all_queries


# Run RRF
if __name__ == "__main__":

    print("===== RAG FUSION =====")

    store = QdrantStore()

    question = input("\nEnter your question: ")

    results, queries = retrieve_rag_fusion(
        store,
        question
    )

    print("\nGenerated Queries:")

    for query in queries:
        print("-", query)

    print("\n===== RRF RANKED DOCUMENTS =====")

    for i, (doc, score) in enumerate(results, start=1):

        print(f"\nRank: {i}")
        print(f"Page: {doc.metadata.get('page')}")
        print(f"RRF Score: {score:.5f}")
        print("Content:", doc.page_content[:500])

    print("\nRRF Completed Successfully!")
