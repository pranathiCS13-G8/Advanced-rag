
def metrics_at_k(ranked_ids, relevant_ids, k=5):

    relevant = set(relevant_ids)
    top = ranked_ids[:k]

    hits = sum(
        chunk_id in relevant for chunk_id in top
    )

    precision = hits / k

    recall = hits / len(relevant) if relevant else 0.0

    first_rank = next(
        (i for i, cid in enumerate(top, 1)
         if cid in relevant),
        None
    )

    reciprocal_rank = (
        1 / first_rank if first_rank else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "reciprocal_rank": reciprocal_rank
    }


# Example evaluation
ranked_ids = ["chunk_2", "chunk_5", "chunk_1", "chunk_4", "chunk_3"]

relevant_ids = ["chunk_1", "chunk_2", "chunk_3"]

metrics = metrics_at_k(
    ranked_ids,
    relevant_ids,
    k=5
)

print("===== RETRIEVAL EVALUATION =====")
print("Precision@5:", metrics["precision"])
print("Recall@5:", metrics["recall"])
print("Reciprocal Rank:", metrics["reciprocal_rank"])
