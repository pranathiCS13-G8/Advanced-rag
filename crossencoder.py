
from qdrant_client import QdrantClient
from fastembed import TextEmbedding
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os

load_dotenv()

# Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# CrossEncoder model
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# Connect to existing Qdrant
client = QdrantClient(url="http://localhost:6333")

# Existing embedding model
embedding_model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Qdrant Store
class QdrantStore:

    def similarity_search_with_score(self, query, k=30):

        query_vector = list(
            embedding_model.query_embed(query)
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

            documents.append((doc, point.score))

        return documents


# CrossEncoder Reranking
def retrieve_and_rerank(
    store,
    question,
    candidate_k=30,
    final_k=5
):

    # Stage 1: Retrieve candidates from Qdrant
    candidates = store.similarity_search_with_score(
        question,
        k=candidate_k
    )

    if not candidates:
        return []

    # Stage 2: CrossEncoder scoring
    pairs = [
        (question, doc.page_content)
        for doc, old_score in candidates
    ]

    scores = reranker.predict(pairs)

    # Stage 3: Sort by CrossEncoder score
    reranked = []

    for (doc, old_score), new_score in zip(candidates, scores):
        reranked.append((doc, float(new_score)))

    reranked.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return reranked[:final_k]


# Answer Generation
def generate_answer(question, results):

    context = ""

    for doc, score in results:
        context += (
            f"\nPage: {doc.metadata.get('page')}\n"
            f"Content: {doc.page_content}\n"
        )

    system = (
        "Answer the question using only the context. "
        "Mention the page number. "
        "If the answer is not in the context, "
        "say 'Not found in the document.'"
    )

    user = f"Context:\n{context}\n\nQuestion: {question}"

    response = llm.invoke([
        ("system", system),
        ("human", user)
    ])

    return response.content.strip()


# Main Execution
if __name__ == "__main__":

    print("===== CROSS-ENCODER RERANKING =====")

    store = QdrantStore()

    question = input("\nEnter your question: ")

    if question.strip():

        hits = retrieve_and_rerank(
            store,
            question,
            candidate_k=30,
            final_k=5
        )

        print("\n===== RERANKED DOCUMENTS =====")

        for i, (doc, score) in enumerate(hits, start=1):

            print(f"\nRank: {i}")
            print(f"Page: {doc.metadata.get('page')}")
            print(f"CrossEncoder Score: {score:.4f}")
            print("Content:", doc.page_content[:500])

        print("\n===== GENERATED ANSWER =====")
        print(generate_answer(question, hits))

    else:
        print("Please enter a valid question.")
