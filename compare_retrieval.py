
from crossencoder import QdrantStore, retrieve_and_rerank


def compare_retrieval(store, question):

    # Baseline retrieval
    baseline = store.similarity_search_with_score(
        question, k=5
    )

    # CrossEncoder reranking
    reranked = retrieve_and_rerank(
        store, question, 30, 5
    )

    print("\n===== BASELINE TOP 5 =====")

    for i, (doc, score) in enumerate(baseline, 1):
        print(
            i,
            f"page={doc.metadata.get('page')}",
            f"vector_score={score:.3f}",
            doc.page_content[:90]
        )

    print("\n===== RERANKED TOP 5 =====")

    for i, (doc, score) in enumerate(reranked, 1):
        print(
            i,
            f"page={doc.metadata.get('page')}",
            f"cross_score={score:.3f}",
            doc.page_content[:90]
        )

    return baseline, reranked


if __name__ == "__main__":

    store = QdrantStore()

    question = input("\nEnter your question: ")

    if question.strip():
        baseline, reranked = compare_retrieval(
            store, question
        )
