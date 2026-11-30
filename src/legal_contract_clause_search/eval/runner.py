"""Run evaluation experiments and write results/eval_<stage>.csv.

    uv run lccs eval --stage chunkers     # which chunking strategy?       (dense search)
    uv run lccs eval --stage search       # dense vs BM25 vs hybrid (+ rerank)
    uv run lccs eval --stage embedders    # bge-small vs bge-base vs voyage-law-2 (if available)
    uv run lccs eval --stage stores       # Qdrant vs Chroma
    uv run lccs eval --stage abstention   # can the system say "no such clause"? -> picks min_rerank_score
    uv run lccs eval                      # all of the above
    uv run lccs eval --split dev          # choose settings on half the contracts ...
    uv run lccs eval --split test         # ... and report on the OTHER half (held-out)

Uses a fixed random sample of contracts (default 50) and a SEPARATE Qdrant folder
(data/qdrant_eval), so it never touches the main index. Indexes are reused on
re-runs if they already exist.

Two evaluation views:
  WITHIN-CONTRACT : "In contract X, where is the governing-law clause?"  (filter doc_id=X)
                    -> hit@1/3/5, MRR, nDCG@10. Tests chunking + embeddings + ranking.
  CORPUS-WIDE     : "Find governing-law clauses" across all sample contracts
                    -> precision@10 and MRR. Tests ranking across many documents (the real product).
Plus:  FILTER CHECK (every hit must satisfy type/date filters), clause integrity,
       chunk stats, query latency.

How much to trust a number (review issue #3):
  *_ci        90% bootstrap interval: how far the metric could move with other questions of the same size
  base_*      what trivial methods score: the first 5 chunks of the contract, or 5 random chunks
  eval_<stage>_by_category.csv   one row per (config, clause category)
  eval_<stage>_worst.csv         the 10 worst questions per config, to read and explain
"""

import csv
import json
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import date

from legal_contract_clause_search.config import Settings
from legal_contract_clause_search.embeddings import EMBEDDERS
from legal_contract_clause_search.eval.goldset import CATEGORY_QUERIES, load_gold, load_negatives
from legal_contract_clause_search.eval.metrics import (
    bootstrap_ci,
    clause_integrity,
    hit_at_k,
    is_relevant,
    mean,
    ndcg_at_k,
    percentile,
    precision_at_k,
    random_hit_at_k,
    reciprocal_rank,
)
from legal_contract_clause_search.ingest import collection_name, ingest, select_contracts
from legal_contract_clause_search.loaders.cuad import load_cuad
from legal_contract_clause_search.model import SearchRequest
from legal_contract_clause_search.model_cache import is_cached
from legal_contract_clause_search.retrieval import Retriever
from legal_contract_clause_search.vectorstore.chroma_store import ChromaStore
from legal_contract_clause_search.vectorstore.qdrant_store import QdrantStore

log = logging.getLogger(__name__)

STAGES = ["chunkers", "search", "embedders", "stores", "abstention"]


@dataclass
class Config:
    label: str
    chunker: str = "clause"
    embedder: str = "bge-small"
    mode: str = "dense"
    rerank: bool = False
    store: str = "qdrant"
    headers: bool | None = None      # None -> use settings.contextual_headers
    header_style: str | None = None  # None -> use settings.header_style


@dataclass
class IndexInfo:
    spans: dict[str, list[tuple[int, int]]]          # doc_id -> chunk spans in document order
    paths: dict[str, list[str | None]] = field(default_factory=dict)   # doc_id -> section path per chunk


def stage_configs(stage: str, settings: Settings) -> list[Config]:
    reranker_ok = is_cached(settings.reranker_model_name, "rerank", settings.models_dir)
    if stage == "chunkers":
        # every chunker WITH headers (as first measured), clause without headers, clause with a path-only header
        return [Config(c, chunker=c, headers=True) for c in ["fixed", "sliding", "recursive", "semantic", "clause"]] + \
               [Config("clause-no-headers", headers=False),
                Config("clause-path-header", headers=True, header_style="path")]
    if stage == "search":
        cfgs = [Config("dense", mode="dense"), Config("sparse (BM25)", mode="sparse"), Config("hybrid", mode="hybrid")]
        if reranker_ok:
            cfgs += [Config("dense + rerank", mode="dense", rerank=True),
                     Config("hybrid + rerank", mode="hybrid", rerank=True)]
        else:
            log.warning("Reranker not downloaded -> rerank configs skipped (run `lccs download-models`).")
        return cfgs
    if stage == "embedders":
        cfgs = [Config("bge-small", embedder="bge-small", mode="hybrid")]
        if is_cached(EMBEDDERS["bge-base"][1], "dense", settings.models_dir):
            cfgs.append(Config("bge-base", embedder="bge-base", mode="hybrid"))
        else:
            log.warning("bge-base not downloaded -> skipped (run `lccs download-models`).")
        if settings.voyage_api_key:
            cfgs.append(Config("voyage-law-2", embedder="voyage-law-2", mode="hybrid"))
        else:
            log.warning("VOYAGE_API_KEY not set -> voyage-law-2 skipped.")
        return cfgs
    if stage == "stores":
        return [Config("qdrant", store="qdrant"), Config("chroma", store="chroma")]
    raise ValueError(f"Unknown stage {stage!r}")


def split_doc_ids(doc_ids: set[str], split: str, seed: int = 1) -> set[str]:
    """Fixed half/half split of the sample: 'dev' to choose settings, 'test' to report them."""
    if split == "all":
        return set(doc_ids)
    ids = sorted(doc_ids)
    random.Random(seed).shuffle(ids)
    half = len(ids) // 2
    if split == "dev":
        return set(ids[:half])
    if split == "test":
        return set(ids[half:])
    raise ValueError(f"split must be all|dev|test, got {split!r}")


def _ci(values: list[float]) -> str:
    lo, hi = bootstrap_ci(values)
    return f"{lo:.3f}-{hi:.3f}"


class Evaluator:
    def __init__(self, settings: Settings, limit: int, k: int, split: str = "all"):
        self.base = settings.model_copy(update={
            "qdrant_path": settings.data_dir / "qdrant_eval",
            "chroma_path": settings.data_dir / "chroma_eval",
            "qdrant_url": None,
            "min_rerank_score": None,      # ranking metrics see every candidate; abstention is measured separately
        })
        self.k = k
        self.split = split
        self.prefix = f"eval{limit}"       # the index covers the whole sample; the split only picks QUESTIONS
        self.contracts = select_contracts(load_cuad(settings), limit)
        self.doc_ids = split_doc_ids({c.doc_id for c in self.contracts}, split)
        self.gold = load_gold(settings, self.doc_ids)
        self.negatives = load_negatives(settings, self.doc_ids)
        self.gold_by_key = {(g.doc_id, g.category): g for g in self.gold}
        self.cache_dir = settings.data_dir / "eval_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._stores: dict = {}
        self.records: dict[str, list[dict]] = {}       # config label -> one dict per within-contract question
        log.info("Eval sample: %d contracts (split=%s: %d questioned), %d gold pairs, %d no-answer pairs",
                 len(self.contracts), split, len(self.doc_ids), len(self.gold), len(self.negatives))

    def store(self, name: str):
        if name not in self._stores:
            self._stores[name] = QdrantStore(self.base) if name == "qdrant" else ChromaStore(self.base)
        return self._stores[name]

    def settings_for(self, cfg: Config) -> Settings:
        headers = self.base.contextual_headers if cfg.headers is None else cfg.headers
        style = cfg.header_style or self.base.header_style
        return self.base.model_copy(update={"contextual_headers": headers, "header_style": style,
                                            "vector_store": cfg.store})

    def ensure_index(self, cfg: Config) -> IndexInfo:
        """Build the index once; cache chunk spans + section paths per contract."""
        s = self.settings_for(cfg)
        coll = collection_name(s, cfg.chunker, cfg.embedder, self.prefix)
        cache = self.cache_dir / f"{cfg.store}__{coll}.json"
        store = self.store(cfg.store)
        if cache.exists() and store.exists(coll):
            data = json.loads(cache.read_text())
            if "spans" in data:                 # older caches have spans only -> rebuild
                log.info("Reusing index %s", coll)
                return IndexInfo({k: [tuple(x) for x in v] for k, v in data["spans"].items()}, data["paths"])
        log.info("Building index %s (%s)", coll, cfg.store)
        _, chunks = ingest(s, cfg.chunker, cfg.embedder, store=store, limit=len(self.contracts),
                           recreate=True, collection_prefix=self.prefix)
        info = IndexInfo({}, {})
        for c in chunks:
            info.spans.setdefault(c.doc_id, []).append((c.char_start, c.char_end))
            info.paths.setdefault(c.doc_id, []).append(c.section_path)
        cache.write_text(json.dumps({"spans": info.spans, "paths": info.paths}))
        return info

    def retriever(self, cfg: Config) -> Retriever:
        s = self.settings_for(cfg).model_copy(update={"rerank": cfg.rerank})
        return Retriever(s, chunker=cfg.chunker, embedder=cfg.embedder, store=self.store(cfg.store),
                         collection_prefix=self.prefix)

    def run_config(self, cfg: Config) -> dict:
        info = self.ensure_index(cfg)
        retriever = self.retriever(cfg)
        mode = retriever.resolve_mode(cfg.mode)
        n_chunks = sum(len(v) for v in info.spans.values())

        # --- within-contract ------------------------------------------------------
        h1, h3, h5, mrr, ndcg, lat = [], [], [], [], [], []
        base_first, base_random = [], []
        records = []
        for g in self.gold:
            doc_spans = info.spans.get(g.doc_id, [])
            doc_rels = [is_relevant(a, b, g.spans) for a, b in doc_spans]
            n_rel = sum(doc_rels)
            for q in CATEGORY_QUERIES[g.category]:
                t = time.perf_counter()
                hits = retriever.search(SearchRequest(query=q, doc_ids=[g.doc_id], top_k=self.k, mode=mode,
                                                      rerank=cfg.rerank))
                lat.append((time.perf_counter() - t) * 1000)
                rels = [is_relevant(h.char_start, h.char_end, g.spans) for h in hits]
                h1.append(hit_at_k(rels, 1)); h3.append(hit_at_k(rels, 3)); h5.append(hit_at_k(rels, 5))
                mrr.append(reciprocal_rank(rels)); ndcg.append(ndcg_at_k(rels, n_rel, 10))
                # baselines: no search at all
                base_first.append(hit_at_k(doc_rels, 5))
                base_random.append(random_hit_at_k(len(doc_spans), n_rel, 5))
                first = next((i for i, r in enumerate(rels, 1) if r), None)
                top = hits[0] if hits else None
                records.append({"label": cfg.label, "doc_id": g.doc_id, "category": g.category, "query": q,
                                "hit@5": h5[-1], "RR": mrr[-1], "first_relevant_rank": first or "",
                                "top1_section": (top.section_path or "") if top else "",
                                "top1_text": " ".join(top.text.split())[:160] if top else ""})
        self.records[cfg.label] = records

        # --- corpus-wide precision@10 and MRR ----------------------------------------
        p10, cmrr = [], []
        scope = sorted(self.doc_ids) if self.split != "all" else None
        for category, queries in CATEGORY_QUERIES.items():
            for q in queries:
                hits = retriever.search(SearchRequest(query=q, top_k=10, mode=mode, rerank=cfg.rerank,
                                                      doc_ids=scope))
                rels = []
                for h in hits:
                    g = self.gold_by_key.get((h.doc_id, category))
                    rels.append(bool(g) and is_relevant(h.char_start, h.char_end, g.spans))
                p10.append(precision_at_k(rels, 10))
                cmrr.append(reciprocal_rank(rels))

        # --- filter check ------------------------------------------------------------
        violations, checked = self.filter_check(retriever, mode, cfg.rerank)

        # --- chunking quality ---------------------------------------------------------
        integrity = mean([clause_integrity(g.spans, info.spans.get(g.doc_id, [])) for g in self.gold])
        cont, with_path, no_path = continuation_stats(info.paths)

        s = self.settings_for(cfg)
        return {
            "label": cfg.label, "chunker": cfg.chunker + header_tag(s),
            "embedder": cfg.embedder, "store": cfg.store, "mode": mode, "rerank": cfg.rerank, "split": self.split,
            "hit@1": round(mean(h1), 3), "hit@3": round(mean(h3), 3), "hit@5": round(mean(h5), 3),
            "hit@5_ci": _ci(h5), "MRR": round(mean(mrr), 3), "MRR_ci": _ci(mrr), "nDCG@10": round(mean(ndcg), 3),
            "corpus_P@10": round(mean(p10), 3), "corpus_P@10_ci": _ci(p10), "corpus_MRR": round(mean(cmrr), 3),
            "base_first5_hit@5": round(mean(base_first), 3), "base_random_hit@5": round(mean(base_random), 3),
            "clause_integrity": round(integrity, 3), "chunks": n_chunks,
            "continuation_share": round(cont / with_path, 3) if with_path else 0.0,
            "unstructured_share": round(no_path / n_chunks, 3) if n_chunks else 0.0,
            "filter_violations": f"{violations}/{checked}",
            "latency_p50_ms": round(percentile(lat, 50), 1), "latency_p95_ms": round(percentile(lat, 95), 1),
            "queries": len(h1),
        }

    def filter_check(self, retriever: Retriever, mode: str, rerank: bool) -> tuple[int, int]:
        rng = random.Random(7)
        types = sorted({c.contract_type for c in self.contracts})
        violations = checked = 0
        for category, queries in CATEGORY_QUERIES.items():
            ctype = rng.choice(types)
            after = date(rng.randint(1996, 2016), 1, 1)
            hits = retriever.search(SearchRequest(query=queries[0], contract_types=[ctype], signed_after=after,
                                                  top_k=10, mode=mode, rerank=rerank))
            for h in hits:
                checked += 1
                latest = h.sign_date_end or h.sign_date      # partial dates match if they COULD be in range
                if h.contract_type != ctype or latest is None or latest < after:
                    violations += 1
        return violations, checked

    def run_abstention(self) -> list[dict]:
        """Review issue #1: can the system say 'this contract has no such clause'?

        Answerable questions (lawyers marked the clause) vs no-answer questions (lawyers found none),
        both asked inside one contract with hybrid + rerank. For each score threshold t:
          answer_kept     share of answerable questions whose correct clause is in the top 5 AND scores >= t
          abstain_correct share of no-answer questions where every hit scores < t (-> empty result)
        The best t balances the two. It becomes MIN_RERANK_SCORE.
        """
        cfg = Config("hybrid + rerank", mode="hybrid", rerank=True)
        self.ensure_index(cfg)
        retriever = self.retriever(cfg)
        if retriever.reranker is None:
            log.warning("Reranker not downloaded -> abstention stage skipped.")
            return []
        pos_best_rel, pos_top, neg_top = [], [], []
        for g in self.gold:
            for q in CATEGORY_QUERIES[g.category]:
                hits = retriever.search(SearchRequest(query=q, doc_ids=[g.doc_id], top_k=5, mode="hybrid", rerank=True))
                rel_scores = [h.score for h in hits if is_relevant(h.char_start, h.char_end, g.spans)]
                pos_best_rel.append(max(rel_scores) if rel_scores else None)
                pos_top.append(hits[0].score if hits else float("-inf"))
        for doc_id, category in self.negatives:
            for q in CATEGORY_QUERIES[category]:
                hits = retriever.search(SearchRequest(query=q, doc_ids=[doc_id], top_k=5, mode="hybrid", rerank=True))
                neg_top.append(hits[0].score if hits else float("-inf"))

        rows = []
        for t10 in range(-100, 101, 5):
            t = t10 / 10
            kept = mean([1.0 if s is not None and s >= t else 0.0 for s in pos_best_rel])
            emptied_pos = mean([1.0 if s < t else 0.0 for s in pos_top])
            abstain = mean([1.0 if s < t else 0.0 for s in neg_top])
            rows.append({"threshold": t, "answer_kept": round(kept, 3), "answerable_emptied": round(emptied_pos, 3),
                         "abstain_correct": round(abstain, 3), "balanced": round((kept + abstain) / 2, 3),
                         "answerable_q": len(pos_top), "no_answer_q": len(neg_top), "split": self.split})
        no_threshold = mean([1.0 if s is not None else 0.0 for s in pos_best_rel])
        log.info("Without a threshold: answer in top 5 for %.3f of answerable questions; "
                 "0.000 of no-answer questions come back empty.", no_threshold)
        return rows

    def close(self):
        for s in self._stores.values():
            s.close()


def header_tag(s: Settings) -> str:
    if not s.contextual_headers:
        return " (no headers)"
    return "" if s.header_style == "type+path" else f" ({s.header_style} header)"


def continuation_stats(paths: dict[str, list[str | None]]) -> tuple[int, int, int]:
    """(continuation chunks, chunks with a section path, chunks without one).

    A continuation chunk is the 2nd+ piece of one clause that was too long for a single chunk:
    it has the same section path as the chunk before it, but its own text doesn't start at the heading.
    """
    cont = with_path = no_path = 0
    for doc_paths in paths.values():
        prev = object()
        for p in doc_paths:
            if p is None:
                no_path += 1
            else:
                with_path += 1
                cont += p == prev
            prev = p
    return cont, with_path, no_path


def _write_csv(path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _by_category(records: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in records:
        groups.setdefault((r["label"], r["category"]), []).append(r)
    return [{"label": lab, "category": cat, "questions": len(rs),
             "hit@5": round(mean([r["hit@5"] for r in rs]), 3), "MRR": round(mean([r["RR"] for r in rs]), 3)}
            for (lab, cat), rs in groups.items()]


def _worst(records: list[dict], n: int = 10) -> list[dict]:
    return sorted(records, key=lambda r: (r["RR"], r["hit@5"]))[:n]


def _print_table(rows: list[dict], cols: list[str]) -> None:
    print("\n| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")


_MAIN_COLS = ["label", "hit@1", "hit@5", "hit@5_ci", "MRR", "MRR_ci", "corpus_P@10", "corpus_P@10_ci", "corpus_MRR",
              "base_first5_hit@5", "base_random_hit@5", "clause_integrity", "continuation_share", "chunks",
              "filter_violations", "latency_p50_ms"]
_ABSTAIN_COLS = ["threshold", "answer_kept", "answerable_emptied", "abstain_correct", "balanced"]


def run(settings: Settings, limit: int = 50, stage: str = "all", k: int = 10, split: str = "all") -> list[dict]:
    stages = STAGES if stage == "all" else [stage]
    ev = Evaluator(settings, limit, k, split)
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    tag = "" if split == "all" else f"_{split}"
    all_rows = []
    try:
        for st in stages:
            if st == "abstention":
                rows = ev.run_abstention()
                out = settings.results_dir / f"eval_abstention{tag}.csv"
                _write_csv(out, rows)
                if rows:
                    best = max(rows, key=lambda r: r["balanced"])
                    print(f"\n## Stage: abstention ({len(ev.doc_ids)} contracts questioned) -> {out}")
                    _print_table([r for r in rows if r["threshold"] in {-5, -3, -2, -1, 0, 1, 2, 3, 5}
                                  or r is best], _ABSTAIN_COLS)
                    print(f"\nBest balanced threshold: {best['threshold']}  (set MIN_RERANK_SCORE={best['threshold']})")
                all_rows += rows
                continue
            rows, records = [], []
            for cfg in stage_configs(st, settings):
                log.info("=== [%s] %s", st, cfg.label)
                rows.append(ev.run_config(cfg))
                records += ev.records[cfg.label]
            out = settings.results_dir / f"eval_{st}{tag}.csv"
            _write_csv(out, rows)
            _write_csv(settings.results_dir / f"eval_{st}{tag}_by_category.csv", _by_category(records))
            _write_csv(settings.results_dir / f"eval_{st}{tag}_worst.csv",
                       [r for lab in ev.records if lab in {c['label'] for c in rows}
                        for r in _worst(ev.records[lab])])
            print(f"\n## Stage: {st}  ({len(ev.contracts)} contracts indexed, {len(ev.doc_ids)} questioned, "
                  f"split={split})  -> {out}")
            _print_table(rows, _MAIN_COLS)
            all_rows += rows
    finally:
        ev.close()
    return all_rows
