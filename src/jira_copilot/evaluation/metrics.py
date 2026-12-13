"""Retrieval metrics.

Recall@k = |relevant ∩ top-k| / min(|relevant|, k)   (capped, so a query with
           more than k relevant issues can still score 1.0)
Precision@k = |relevant ∩ top-k| / k
MRR = 1 / rank of the first relevant result (0 if none in the top 10)
"""
from __future__ import annotations

import numpy as np


def recall_at_k(ranked: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / min(len(relevant), k)


def precision_at_k(ranked: list[str], relevant: set[str], k: int = 5) -> float:
    return len(set(ranked[:k]) & relevant) / k


def reciprocal_rank(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    for i, key in enumerate(ranked[:k], 1):
        if key in relevant:
            return 1.0 / i
    return 0.0


def mean(xs) -> float:
    xs = list(xs)
    return float(np.mean(xs)) if xs else 0.0
