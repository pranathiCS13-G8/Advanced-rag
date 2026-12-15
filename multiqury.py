
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os

# Load environment variables
load_dotenv()

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# Multi-Query Generation
def generate_multi_queries(question, n=3):

    prompt = (
        f"Generate {n} distinct search queries to retrieve "
        "relevant passages for this question. "
        "Cover synonyms, alternative phrasings, and key concepts. "
        "Return ONLY one query per line, with no numbering "
        "or extra text.\n\n"
        f"Question: {question}"
    )

    # Get response from LLM
    raw = llm.invoke(prompt).content.strip()

    # Extract generated queries
    variants = [
        line.strip("-•* 0123456789.").strip()
        for line in raw.splitlines()
        if line.strip()
    ]

    # Always include original question first
    queries = [question] + [
        q for q in variants
        if q.lower() != question.lower()
    ]

    # Remove duplicates
    unique_queries = list(dict.fromkeys(queries))

    return unique_queries[:n + 1]


# Main execution
if __name__ == "__main__":

    print("===== ADVANCED RAG: MULTI-QUERY GENERATION =====")

    question = input("\nEnter your question: ")

    if question.strip():

        queries = generate_multi_queries(question)

        print("\nOriginal Question:")
        print(question)

        print("\nGenerated Search Queries:")

        for i, query in enumerate(queries, 1):
            print(f"\n{i}. {query}")

        print("\nTotal Queries:", len(queries))

    else:
        print("Please enter a valid question.")
