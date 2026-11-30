import pytest

from legal_contract_clause_search.eval.metrics import (
    clause_integrity,
    hit_at_k,
    ndcg_at_k,
    overlaps,
    precision_at_k,
    reciprocal_rank,
)


def test_overlaps():
    assert overlaps(51800, 52300, 52061, 52151)        # gold fully inside chunk
    assert overlaps(51800, 52100, 52061, 52151)        # chunk holds the start
    assert overlaps(52100, 52400, 52061, 52151)        # chunk holds the end
    assert not overlaps(3000, 3400, 52061, 52151)      # far away
    assert not overlaps(52151, 52400, 52061, 52151)    # touching edges only (end is exclusive)


def test_rank_metrics():
    rels = [False, True, False, True]
    assert hit_at_k(rels, 1) == 0.0
    assert hit_at_k(rels, 2) == 1.0
    assert reciprocal_rank(rels) == 0.5
    assert reciprocal_rank([False, False]) == 0.0
    assert precision_at_k(rels, 4) == 0.5


def test_ndcg():
    assert ndcg_at_k([True, False], n_relevant=1, k=10) == 1.0          # perfect
    assert ndcg_at_k([False, False], n_relevant=1, k=10) == 0.0
    assert ndcg_at_k([False, True], n_relevant=1, k=10) == pytest.approx(0.6309, abs=1e-3)


def test_clause_integrity():
    gold = [(10, 20), (30, 60)]
    assert clause_integrity(gold, [(0, 25), (25, 50), (50, 80)]) == 0.5   # 2nd gold is split
    assert clause_integrity(gold, [(0, 100)]) == 1.0


def test_random_baseline():
    from legal_contract_clause_search.eval.metrics import random_hit_at_k
    assert random_hit_at_k(10, 0, 5) == 0.0
    assert random_hit_at_k(4, 1, 5) == 1.0
    assert abs(random_hit_at_k(10, 1, 5) - 0.5) < 1e-9          # 5 of 10 picked -> 50% to include the 1 relevant


def test_bootstrap_ci_brackets_the_mean():
    from legal_contract_clause_search.eval.metrics import bootstrap_ci
    lo, hi = bootstrap_ci([1.0] * 30 + [0.0] * 70)
    assert lo < 0.3 < hi and hi - lo < 0.2
    assert bootstrap_ci([1.0, 1.0]) == (1.0, 1.0)


def test_continuation_stats():
    from legal_contract_clause_search.eval.runner import continuation_stats
    # doc a: "1 Term" split in 2 pieces, then "2 Fees";  doc b: unstructured
    assert continuation_stats({"a": ["1 Term", "1 Term", "2 Fees"], "b": [None, None]}) == (1, 3, 2)


def test_dev_test_split_is_disjoint_and_complete():
    from legal_contract_clause_search.eval.runner import split_doc_ids
    ids = {f"d{i}" for i in range(11)}
    dev, test = split_doc_ids(ids, "dev"), split_doc_ids(ids, "test")
    assert dev.isdisjoint(test) and dev | test == ids
