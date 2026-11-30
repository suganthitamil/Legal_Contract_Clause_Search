"""Search:  query -> (dense and/or BM25 query vectors) -> filtered vector search -> [rerank] -> hits.

    retriever = Retriever(settings)
    hits = retriever.search(SearchRequest(query="governing law", contract_types=["License"]))

Search modes:
  dense  : embeddings only (meaning)
  sparse : BM25 only (exact words)
  hybrid : both, fused with Reciprocal Rank Fusion   <- default
Optional extras:
  rerank           : cross-encoder re-scores the top `rerank_candidates`
  max_per_contract : diversity — at most N chunks from the same contract
"""

import logging

from legal_contract_clause_search.config import Settings
from legal_contract_clause_search.embeddings import get_embedder
from legal_contract_clause_search.index_meta import read_meta
from legal_contract_clause_search.ingest import collection_name, meta_key
from legal_contract_clause_search.model import SearchHit, SearchRequest, SearchResponse
from legal_contract_clause_search.rerank import get_reranker
from legal_contract_clause_search.sparse import BM25Encoder
from legal_contract_clause_search.vectorstore import StoredHit, VectorStore, get_store

log = logging.getLogger(__name__)


def to_hit(h: StoredHit) -> SearchHit:
    p = h.payload
    return SearchHit(score=h.score, chunk_id=p["chunk_id"], doc_id=p["doc_id"], title=p.get("title", ""),
                     contract_type=p["contract_type"], sign_date=p.get("sign_date"),
                     section_path=p.get("section_path"), text=p["text"],
                     char_start=p["char_start"], char_end=p["char_end"],
                     sign_date_end=p.get("sign_date_end"), sign_date_precision=p.get("sign_date_precision"))


def limit_per_contract(hits: list[SearchHit], n: int) -> list[SearchHit]:
    seen: dict[str, int] = {}
    out = []
    for h in hits:
        if seen.get(h.doc_id, 0) < n:
            out.append(h)
            seen[h.doc_id] = seen.get(h.doc_id, 0) + 1
    return out


class Retriever:
    def __init__(self, settings: Settings, chunker: str | None = None, embedder: str | None = None,
                 store: VectorStore | None = None, collection_prefix: str | None = None):
        self.settings = settings
        self.store = store or get_store(settings)
        self.embedder = get_embedder(embedder or settings.embedder, settings)
        self.collection = collection_name(settings, chunker or settings.chunker, self.embedder.name,
                                          collection_prefix)
        meta = read_meta(settings.index_meta_path, meta_key(self.store.name, self.collection)) or {}
        avg_len = meta.get("bm25_avg_len")
        self.undated_docs: dict[str, str] = meta.get("undated_docs", {})
        self.bm25 = BM25Encoder(avg_len) if avg_len else None
        self._reranker_checked = False
        self._reranker = None

    @property
    def reranker(self):
        if not self._reranker_checked:
            self._reranker = get_reranker(self.settings)
            self._reranker_checked = True
        return self._reranker

    def resolve_mode(self, requested: str | None) -> str:
        mode = requested or self.settings.search_mode
        if mode in ("sparse", "hybrid") and (not self.store.supports_sparse or self.bm25 is None):
            log.warning("%s search unavailable for this index (%s) -> using dense", mode, self.store.name)
            return "dense"
        return mode

    def search(self, req: SearchRequest) -> list[SearchHit]:
        return self._search(req)[0]

    def query(self, req: SearchRequest) -> SearchResponse:
        """`search` plus what the user needs to read the result: was anything relevant found,
        and did a filter leave contracts out?  Used by the API and CLI."""
        hits, dropped = self._search(req)
        undated = self.excluded_undated(req)
        reason = None
        if not hits:
            reason = (f"No clause scored above the relevance threshold ({dropped} candidates were weaker matches)."
                      if dropped else "No clause matches the filters.")
        if undated:
            reason = (reason + " " if reason else "") + \
                f"{undated} contract(s) with no sign date were left out by the date filter."
        return SearchResponse(hits=hits, no_match=not hits, reason=reason, below_threshold=dropped,
                              excluded_undated=undated)

    def excluded_undated(self, req: SearchRequest) -> int:
        if not (req.signed_after or req.signed_before):
            return 0
        types = set(req.contract_types or [])
        docs = set(req.doc_ids or [])
        return sum(1 for doc, ctype in self.undated_docs.items()
                   if (not types or ctype in types) and (not docs or doc in docs))

    def _search(self, req: SearchRequest) -> tuple[list[SearchHit], int]:
        """Returns (hits, number of candidates dropped by the relevance threshold)."""
        mode = self.resolve_mode(req.mode)
        use_rerank = (self.settings.rerank if req.rerank is None else req.rerank) and self.reranker is not None

        n = req.top_k
        if use_rerank:
            n = max(n, self.settings.rerank_candidates)
        if req.max_per_contract:
            n = min(n * 4, 200)        # over-fetch, then thin out per contract

        dense = self.embedder.embed_query(req.query) if mode in ("dense", "hybrid") else None
        sparse = self.bm25.encode_query(req.query) if mode in ("sparse", "hybrid") else None
        hits = [to_hit(h) for h in self.store.search(self.collection, req, n, mode, dense, sparse)]

        dropped = 0
        if use_rerank:
            hits = self.reranker.rerank(req.query, hits)
            if self.settings.min_rerank_score is not None:
                kept = [h for h in hits if h.score >= self.settings.min_rerank_score]
                dropped, hits = len(hits) - len(kept), kept
        if req.max_per_contract:
            hits = limit_per_contract(hits, req.max_per_contract)
        return hits[:req.top_k], dropped

    def count(self) -> int:
        return self.store.count(self.collection)

    def close(self) -> None:
        self.store.close()
