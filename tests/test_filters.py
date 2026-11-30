"""Filters are the brief's hard requirement, so test them against a real (in-memory) Qdrant."""

from datetime import date

import numpy as np
import pytest
from qdrant_client import QdrantClient

from legal_contract_clause_search.model import Chunk, SearchFilters
from legal_contract_clause_search.sparse import BM25Encoder
from legal_contract_clause_search.vectorstore.chroma_store import build_where
from legal_contract_clause_search.vectorstore.qdrant_store import QdrantStore

ROWS = [  # doc_id, type, sign_date, text
    ("a", "License", date(2016, 5, 1), "licensee shall pay royalties"),
    ("b", "License", date(2010, 1, 1), "licensee may terminate for convenience"),
    ("c", "Distributor", date(2018, 3, 1), "distributor territory is exclusive"),
    ("d", "License", None, "governing law is new york"),
]


@pytest.fixture
def store():
    s = QdrantStore(client=QdrantClient(":memory:"))
    s.create("t", dim=4)
    chunks = [Chunk(chunk_id=f"{d}::x::0", doc_id=d, text=t, char_start=0, char_end=len(t), chunk_index=0,
                    section_path=None, contract_type=ty, sign_date=sd) for d, ty, sd, t in ROWS]
    rng = np.random.default_rng(0)
    dense = rng.normal(size=(len(chunks), 4)).astype(np.float32)
    bm25 = BM25Encoder.fit([c.text for c in chunks])
    s.upsert("t", chunks, dense, [bm25.encode_document(c.text) for c in chunks])
    s.bm25 = bm25
    return s


def _ids(hits):
    return sorted(h.payload["doc_id"] for h in hits)


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_type_and_date_filter(store, mode):
    f = SearchFilters(contract_types=["License"], signed_after=date(2015, 1, 1))
    hits = store.search("t", f, 10, mode, dense=np.ones(4), sparse=store.bm25.encode_query("licensee"))
    assert _ids(hits) == ["a"]          # b too old, c wrong type, d has no date


def test_no_filter_returns_all(store):
    assert _ids(store.search("t", SearchFilters(), 10, "dense", dense=np.ones(4))) == ["a", "b", "c", "d"]


def test_doc_filter_and_before(store):
    f = SearchFilters(signed_before=date(2012, 12, 31))
    assert _ids(store.search("t", f, 10, "dense", dense=np.ones(4))) == ["b"]
    f = SearchFilters(doc_ids=["c", "d"])
    assert _ids(store.search("t", f, 10, "dense", dense=np.ones(4))) == ["c", "d"]


def test_sparse_matches_keywords(store):
    hits = store.search("t", SearchFilters(), 1, "sparse", sparse=store.bm25.encode_query("exclusive territory"))
    assert hits[0].payload["doc_id"] == "c"


def test_chroma_where_clause():
    assert build_where(SearchFilters()) is None
    assert build_where(SearchFilters(contract_types=["License"])) == {"contract_type": {"$in": ["License"]}}
    w = build_where(SearchFilters(contract_types=["License"], signed_after=date(2015, 1, 2)))
    # signed_after compares the LATEST possible date (partial dates match if they could be in range)
    assert w == {"$and": [{"contract_type": {"$in": ["License"]}}, {"sign_date_end_int": {"$gte": 20150102}}]}


def test_partial_date_matches_if_it_could_be_in_range():
    """Review issue #5: a contract dated only '2015' must not vanish from a 2015-06-01 filter."""
    s = QdrantStore(client=QdrantClient(":memory:"))
    s.create("p", dim=4)
    c = Chunk(chunk_id="y::x::0", doc_id="y", text="t", char_start=0, char_end=1, chunk_index=0, section_path=None,
              contract_type="License", sign_date=date(2015, 1, 1), sign_date_end=date(2015, 12, 31),
              sign_date_precision="year")
    s.upsert("p", [c], np.ones((1, 4), np.float32))
    hit = lambda f: _ids(s.search("p", f, 10, "dense", dense=np.ones(4)))
    assert hit(SearchFilters(signed_after=date(2015, 6, 1))) == ["y"]
    assert hit(SearchFilters(signed_before=date(2015, 3, 1))) == ["y"]
    assert hit(SearchFilters(signed_after=date(2016, 1, 1))) == []


def test_contract_type_is_case_insensitive_and_typos_are_rejected():
    assert SearchFilters(contract_types=["license", " DISTRIBUTOR "]).contract_types == ["License", "Distributor"]
    with pytest.raises(ValueError, match="Valid values"):
        SearchFilters(contract_types=["Licence"])


def test_parse_sign_date_partial_formats():
    from legal_contract_clause_search.loaders.cuad import SignDate, parse_sign_date
    assert parse_sign_date("5/8/14") == SignDate(date(2014, 5, 8), date(2014, 5, 8), "day")
    assert parse_sign_date("09/[]/2019") == SignDate(date(2019, 9, 1), date(2019, 9, 30), "month")
    assert parse_sign_date("[]/[]/2015").precision == "year"
    assert parse_sign_date("07/31/2000; 07/[]/2000").start == date(2000, 7, 31)
    assert parse_sign_date("[]/[]/20[]") == SignDate()
    assert parse_sign_date(float("nan")) == SignDate()
