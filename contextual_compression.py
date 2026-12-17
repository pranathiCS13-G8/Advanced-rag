
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from qdrant_client import QdrantClient
from fastembed import TextEmbedding
from langchain_core.documents import Document

load_dotenv()

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# Connect to existing Qdrant
client = QdrantClient(url="http://localhost:6333")

# Existing embedding model
embedding_model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Retrieve documents from Qdrant
def retrieve_documents(question, k=5):

    query_vector = list(
        embedding_model.query_embed(question)
    )[0].tolist()

    response = client.query_points(
        collection_name="pdf_chunks",
        query=query_vector,
        limit=k,
        with_payload=True
    )

    docs = []

    for point in response.points:
        payload = point.payload or {}

        doc = Document(
            page_content=payload.get("page_content", ""),
            metadata=payload.get("metadata", {})
        )

        docs.append(doc)

    return docs


# Contextual Compression
def compress_context(question, docs, llm):

    compressed = []

    for doc in docs:

        prompt = (
            "Extract only exact sentences from the source that help answer "
            "the question. Do not invent or paraphrase facts. "
            "If none are relevant, return NONE.\n\n"
            f"Question: {question}\n"
            f"Source:\n{doc.page_content}"
        )

        response = llm.invoke(
            [("human", prompt)]
        ).content.strip()

        if response.upper() != "NONE":

            compressed.append({
                "page": doc.metadata.get("page"),
                "text": response
            })

    return compressed


# Main execution
if __name__ == "__main__":

    print("===== CONTEXTUAL COMPRESSION =====")

    question = input("\nEnter your question: ")

    if question.strip():

        docs = retrieve_documents(question, k=5)

        print("\n===== ORIGINAL RETRIEVED DOCUMENTS =====")

        for doc in docs:
            print("\nPage:", doc.metadata.get("page"))
            print(doc.page_content[:300])

        compressed = compress_context(
            question,
            docs,
            llm
        )

        print("\n===== COMPRESSED CONTEXT =====")

        for item in compressed:
            print("\nPage:", item["page"])
            print("Relevant Text:", item["text"])

        print("\nContextual Compression Completed!")

    else:
        print("Please enter a valid question.")
