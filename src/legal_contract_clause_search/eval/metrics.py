"""Retrieval metrics. `rels` = list of booleans, one per returned hit in rank order:
True if that hit overlaps a lawyer-highlighted (gold) clause.

  hit@k (Recall@k)  : is at least one relevant chunk in the top k?        (1 or 0 per query)
  MRR               : 1 / rank of the FIRST relevant chunk (0 if none)     -> rewards ranking it high
  nDCG@k            : all relevant chunks, discounted by rank, vs the ideal ordering
  precision@k       : fraction of the top k that are relevant
  clause integrity  : fraction of gold clauses that fit ENTIRELY inside one chunk (chunking quality)
"""

import math


def overlaps(chunk_start: int, chunk_end: int, gold_start: int, gold_end: int) -> bool:
    """Ranges share at least one character (end is exclusive, like slicing)."""
    return chunk_start < gold_end and gold_start < chunk_end


def is_relevant(start: int, end: int, gold_spans: list[tuple[int, int]]) -> bool:
    return any(overlaps(start, end, gs, ge) for gs, ge in gold_spans)


def hit_at_k(rels: list[bool], k: int) -> float:
    return 1.0 if any(rels[:k]) else 0.0


def reciprocal_rank(rels: list[bool]) -> float:
    for i, r in enumerate(rels, 1):
        if r:
            return 1.0 / i
    return 0.0


def ndcg_at_k(rels: list[bool], n_relevant: int, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(rels[:k]) if r)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(n_relevant, k)))
    return dcg / ideal if ideal > 0 else 0.0


def precision_at_k(rels: list[bool], k: int) -> float:
    return sum(rels[:k]) / k if k else 0.0


def clause_integrity(gold_spans: list[tuple[int, int]], chunk_spans: list[tuple[int, int]]) -> float:
    if not gold_spans:
        return 0.0
    inside = sum(any(cs <= gs and ge <= ce for cs, ce in chunk_spans) for gs, ge in gold_spans)
    return inside / len(gold_spans)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    idx = min(len(v) - 1, max(0, math.ceil(p / 100 * len(v)) - 1))
    return v[idx]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def random_hit_at_k(n_chunks: int, n_relevant: int, k: int) -> float:
    """Chance baseline: probability that k chunks picked at random include a relevant one."""
    if n_relevant == 0:
        return 0.0
    if n_chunks <= k:
        return 1.0
    return 1.0 - math.comb(n_chunks - n_relevant, k) / math.comb(n_chunks, k)


def bootstrap_ci(values: list[float], n: int = 1000, seed: int = 0, lo: float = 5, hi: float = 95) -> tuple[float, float]:
    """Resample the per-question scores n times -> (5th, 95th) percentile of the mean.

    Shows how much a metric could move with a different set of questions of the same size.
    """
    if not values:
        return 0.0, 0.0
    import random

    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(lo / 100 * n)], means[min(n - 1, int(hi / 100 * n))]
