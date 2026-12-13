"""Exact NDCG@K, Recall@K, and HitRate@K implementations matching task specifications."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def dcg_at_k(recommended_items: Sequence[int], relevant_set: set[int], k: int) -> float:
    """Compute Discounted Cumulative Gain at cutoff k with 1-based positions."""
    if k <= 0 or not relevant_set or not recommended_items:
        return 0.0
    score = 0.0
    for idx, item_id in enumerate(recommended_items[:k], start=1):
        if item_id in relevant_set:
            score += 1.0 / math.log2(idx + 1)
    return score


def idcg_at_k(num_relevant: int, k: int) -> float:
    """Compute Ideal DCG at cutoff k for binary relevance."""
    limit = min(k, num_relevant)
    if limit <= 0:
        return 0.0
    return sum(1.0 / math.log2(idx + 1) for idx in range(1, limit + 1))


def ndcg_at_k(recommended_items: Sequence[int], relevant_set: set[int], k: int = 10) -> float:
    """Compute Normalized Discounted Cumulative Gain at cutoff k."""
    if not relevant_set:
        return 0.0
    idcg = idcg_at_k(len(relevant_set), k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(recommended_items, relevant_set, k) / idcg


def recall_at_k(recommended_items: Sequence[int], relevant_set: set[int], k: int = 100) -> float:
    """Compute Recall@k = |recommended[:k] intersect R_q| / |R_q|."""
    if not relevant_set:
        return 0.0
    hits = sum(1 for item_id in recommended_items[:k] if item_id in relevant_set)
    return hits / len(relevant_set)


def hit_rate_at_k(recommended_items: Sequence[int], relevant_set: set[int], k: int = 10) -> float:
    """Return 1.0 if at least one relevant item appears in top-k, else 0.0."""
    if not relevant_set:
        return 0.0
    return 1.0 if any(item_id in relevant_set for item_id in recommended_items[:k]) else 0.0


def evaluate_predictions(
    preds: dict[str, Sequence[int]],
    ground_truth: dict[str, set[int]],
    ks: Iterable[int] = (10, 50, 100),
) -> dict[str, float]:
    """Evaluate average NDCG@10, HitRate@10, and Recall@k over all ground-truth queries."""
    n_queries = len(ground_truth)
    if n_queries == 0:
        return {"n_queries": 0, "ndcg@10": 0.0, "hit_rate@10": 0.0}

    ks_list = sorted(set(int(k) for k in ks))
    ndcg10_sum = 0.0
    hr10_sum = 0.0
    recall_sums = {k: 0.0 for k in ks_list}

    for req_id, rel_set in ground_truth.items():
        recs = preds.get(req_id, [])
        ndcg10_sum += ndcg_at_k(recs, rel_set, k=10)
        hr10_sum += hit_rate_at_k(recs, rel_set, k=10)
        for k in ks_list:
            recall_sums[k] += recall_at_k(recs, rel_set, k=k)

    metrics: dict[str, float] = {
        "n_queries": float(n_queries),
        "ndcg@10": round(ndcg10_sum / n_queries, 6),
        "hit_rate@10": round(hr10_sum / n_queries, 6),
    }
    for k in ks_list:
        metrics[f"recall@{k}"] = round(recall_sums[k] / n_queries, 6)
    return metrics
