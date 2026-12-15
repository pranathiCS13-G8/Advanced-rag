
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from langchain_core.documents import Document

load_dotenv()

# LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# Embedding model
embedding_model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Qdrant connection
client = QdrantClient(url="http://localhost:6333")

TOP_K = 4


def generate_hypothetical_doc(question):

    prompt = (
        "Write a concise, factual 1-paragraph passage "
        "(about 100-150 words) that directly answers "
        "the question as if excerpted from a technical "
        "manual or textbook.\n\n"
        f"Question: {question}"
    )

    return llm.invoke(
        [("human", prompt)]
    ).content.strip()


def retrieve_hyde(question, k=TOP_K):

    hyp_doc = generate_hypothetical_doc(question)

    hyp_vector = list(
        embedding_model.embed([hyp_doc])
    )[0].tolist()

    response = client.query_points(
        collection_name="pdf_chunks",
        query=hyp_vector,
        limit=k,
        with_payload=True
    )

    results = []

    for point in response.points:

        payload = point.payload or {}

        doc = Document(
            page_content=payload.get("page_content", ""),
            metadata=payload.get("metadata", {})
        )

        results.append((doc, 1.0))

    return results, hyp_doc


if __name__ == "__main__":

    print("===== HYDE RETRIEVAL =====")

    question = input("\nEnter your question: ")

    results, hypothetical_doc = retrieve_hyde(question)

    print("\nHypothetical Document:")
    print(hypothetical_doc)

    print("\nRetrieved Documents:")

    for i, (doc, score) in enumerate(results, 1):
        print(f"\nRank: {i}")
        print("Page:", doc.metadata.get("page"))
        print("Content:", doc.page_content[:400])

    print("\nHyDE Completed Successfully!")
