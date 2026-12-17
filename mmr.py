
from qdrant_client import QdrantClient
from fastembed import TextEmbedding
from langchain_core.documents import Document
import numpy as np

# Connect to existing Qdrant
client = QdrantClient(url="http://localhost:6333")

# Existing embedding model
embedding_model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b) + 1e-10
    )


def mmr_retrieval(
    question,
    k=5,
    fetch_k=30,
    lambda_mult=0.5
):

    # Stage 1: Retrieve candidate documents
    query_vector = list(
        embedding_model.query_embed(question)
    )[0].tolist()

    response = client.query_points(
        collection_name="pdf_chunks",
        query=query_vector,
        limit=fetch_k,
        with_payload=True
    )

    points = response.points

    if not points:
        return []

    documents = [
        Document(
            page_content=(point.payload or {}).get("page_content", ""),
            metadata=(point.payload or {}).get("metadata", {})
        )
        for point in points
    ]

    # Stage 2: Generate candidate embeddings
    doc_vectors = np.array([
        vector.tolist()
        for vector in embedding_model.embed(
            [doc.page_content for doc in documents]
        )
    ])

    query_vector = np.array(query_vector)

    # Stage 3: Calculate relevance scores
    relevance = np.array([
        cosine_similarity(query_vector, vector)
        for vector in doc_vectors
    ])

    # Stage 4: MMR selection
    selected = []
    remaining = list(range(len(documents)))

    while remaining and len(selected) < k:

        mmr_scores = []

        for idx in remaining:

            if not selected:
                diversity_penalty = 0
            else:
                diversity_penalty = max(
                    cosine_similarity(
                        doc_vectors[idx],
                        doc_vectors[s]
                    )
                    for s in selected
                )

            score = (
                lambda_mult * relevance[idx]
                - (1 - lambda_mult) * diversity_penalty
            )

            mmr_scores.append((idx, score))

        best_idx = max(
            mmr_scores,
            key=lambda item: item[1]
        )[0]

        selected.append(best_idx)
        remaining.remove(best_idx)

    return [documents[i] for i in selected]


# Main execution
if __name__ == "__main__":

    print("===== MMR RETRIEVAL =====")

    question = input("\nEnter your question: ")

    if question.strip():

        mmr_docs = mmr_retrieval(
            question,
            k=5,
            fetch_k=30,
            lambda_mult=0.5
        )

        for i, doc in enumerate(mmr_docs, 1):
            print(f"\nRank: {i}")
            print(f"Page: {doc.metadata.get('page')}")
            print("Content:", doc.page_content[:100])

        print("\nMMR Retrieval Completed!")
