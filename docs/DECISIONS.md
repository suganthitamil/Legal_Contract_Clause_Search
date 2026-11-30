# Decisions

Format: Decision · Options considered · Why · Evidence

## D1 — Contract text comes from CUAD_v1.json, metadata from master_clauses.csv (2026-11-13)
- **Options:** (a) `full_contract_txt/*.txt` + CSV, (b) `CUAD_v1.json` + CSV
- **Chosen:** (b)
- **Why:**
  - txt folder has only 499 files; CSV and JSON both have 510.
  - The JSON text is exactly the text that CUAD's gold clause offsets (`answer_start`) point into → Phase 5 evaluation lines up with no re-alignment.
- **Join rule:** key = lower-case letters + digits of the name (`make_key`). Raw names differ in spaces, dots, `.pdf`, trailing spaces.
- **Evidence:** raw stem match left 22 unmatched txt↔CSV; alnum key gives 510/510 JSON↔CSV matches, 0 warnings.

## D2 — Sign date = CSV "Agreement Date-Answer", format `%m/%d/%y`
- **Evidence:** 416/510 (82%) parse; 45 empty, rest in other formats → `None` for now (improve later).

## D3 — Contract type = keyword rules on the title → ~25 canonical types
- **Options:** (a) text after the last "-" in the filename, (b) official CUAD PDF folder names, (c) ordered keyword rules on the title
- **Chosen:** (c) `CONTRACT_TYPE_RULES` in `loaders/cuad.py`
- **Why:**
  - (a) gave 253 distinct types, 200 used once (e.g. "10.1_Development Agreement", "Branding Agreement") → useless as a filter.
  - (b) are lawyer labels but only 407 PDFs exist → cover 406/510 contracts; also duplicated spellings (`Affiliate_Agreements` vs `Affiliate Agreement`).
  - (c) covers all 510; we use (b) as an **answer key** to measure (c).
- **Rule:** first keyword found wins; specific before general (`co-branding` before `service`). No match → "Other".
- **Evidence:** 25 types, 6 "Other"; 397/406 = 98% agreement with official folder labels.

## How the evidence below was measured
`uv run lccs eval` (see `eval/runner.py`). For a fixed random sample of contracts, CUAD's lawyer
highlights for 10 clause categories are the answer key; each category has 2 questions phrased
like a user would ask (not copied from the contract). A chunk is relevant if it overlaps a highlight.
- **hit@k**: correct clause in the top k (within the right contract). **MRR**: 1/rank of the first correct chunk.
- **corpus P@10**: share of the top 10 that are correct when searching all sample contracts.
- **clause integrity**: share of highlighted clauses that fit inside one chunk.
⚠️ Numbers so far are from a **20-contract sample (96 clause/contract pairs, 192 queries)**, run on battery.
Re-run with `uv run lccs eval` (50 contracts) to confirm.

## D4 — Search mode: hybrid (dense + BM25, Reciprocal Rank Fusion) — 2026-11-17
- **Options:** dense only, BM25 only, hybrid (+ reranking once the model is downloaded)
- **Chosen:** hybrid (`SEARCH_MODE=hybrid`, the default)
- **Evidence (clause chunker, bge-small, 20 contracts):**

  | mode | hit@1 | hit@5 | MRR | corpus P@10 | p50 latency |
  |---|---|---|---|---|---|
  | dense | 0.359 | 0.729 | 0.514 | 0.285 | 22 ms |
  | sparse (BM25) | 0.323 | 0.682 | 0.471 | 0.255 | 20 ms |
  | **hybrid** | **0.474** | **0.786** | **0.603** | **0.340** | 52 ms |
- **Why:** hybrid is best on every quality metric (+32% hit@1 over dense). Embeddings and keywords
  fail on different queries, so fusing them recovers misses from both. Cost: ~30 ms more per query.
- **Filters:** 0 violations across all modes (199 filtered hits checked).
- **Re-checked after D5 (no contextual headers):** hybrid still wins — hit@1 0.505, hit@5 0.786,
  MRR 0.627, corpus P@10 0.335 (dense 0.438 / 0.745 / 0.567 / 0.320; BM25 0.328 / 0.688 / 0.479 / 0.250).
- **Open:** reranking not measured yet (model needs `lccs download-models` off the office network).

## D5 — Chunking: clause-aware, WITHOUT contextual headers — 2026-11-18
- **Options:** fixed (384 tokens), sliding window (384, overlap 64), recursive, semantic, clause-aware;
  clause with vs without a "type | section path" header prepended before embedding.
- **Chosen:** clause chunker, `CONTEXTUAL_HEADERS=false` (section path is still stored and shown — just not embedded).
- **Evidence (dense search, bge-small, 20 contracts, 192 within-contract questions):**

  | chunker | hit@1 | hit@5 | MRR | corpus P@10 | clause integrity | chunks |
  |---|---|---|---|---|---|---|
  | fixed | 0.422 | 0.797 | 0.576 | 0.275 | 0.853 | 596 |
  | sliding | 0.406 | 0.812 | 0.574 | 0.290 | 0.955 | 710 |
  | recursive | 0.401 | 0.776 | 0.557 | 0.280 | 0.981 | 879 |
  | semantic | 0.370 | 0.693 | 0.507 | 0.260 | 0.979 | 1135 |
  | clause + headers | 0.359 | 0.729 | 0.514 | 0.285 | 0.988 | 1211 |
  | **clause, no headers** | **0.438** | 0.745 | 0.567 | **0.320** | **0.988** | 1211 |
- **Why:**
  - Clause (no headers) has the best hit@1 and corpus precision, and keeps 98.8% of lawyer-highlighted
    clauses whole — fixed-size chunking cuts 15% of them in two.
  - Fixed/sliding look strong on hit@5/MRR partly because their chunks are 2x bigger: a big chunk
    overlaps the answer more easily (the overlap metric rewards size), but returns ~380 tokens with
    the clause buried inside. For a CLAUSE search engine the clause itself is the better result.
  - **Headers hurt (surprise):** prepending "type | section path" lowered every metric (hit@1 −18%).
    Hypothesis (not yet proven): the prefix is a large share of short chunks, and identical
    "X agreement" prefixes inside one contract pull vectors together. Worth re-testing with a
    section-path-only header and with larger models.
  - Semantic chunking: worst ranking and slowest to build (embeds every sentence) → dropped.
- **Ignore latency in this table:** later runs happened under memory pressure (same search: 22 ms earlier vs 162 ms).

---

# Week 2 review (2026-11-25) — six silent failures and what changed

Measured on a **50-contract sample split in half** (`--split dev` = 25 contracts used to choose settings,
`--split test` = the other 25, kept for reporting). Ranges are 90% bootstrap intervals. Numbers below are
**dev** unless marked; the test-half runs and the embedder comparison were stopped twice by low laptop memory
and are still to do.

## D6 — Keep legal modal and negation words in BM25 (review #2) — 2026-11-25
- **Problem:** `sparse.py` dropped `no, not, nor, shall, may, must, without` as stopwords, so
  "Party shall be liable…" and "Party shall NOT be liable…" had identical keyword vectors.
- **Chosen:** `LEGAL_KEEP` removed from `STOPWORDS`. Tests: the two sentences now differ, and a negated
  query ranks the negated clause first.

## D7 — Partial sign dates, "could be in range" filters, visible exclusions (review #5) — 2026-11-25
- **Finding:** the 49 unparsed dates were not other formats (the review's guess) but **partial dates with
  blanks**: `[]/[]/2015`, `09/[]/2019`. `parse_sign_date()` stores earliest/latest day + precision.
- **Evidence:** dated contracts 416 → **455**; undated 94 → **55** (13 month-only, 25 year-only).
- **Filter rule:** `signed_after` compares the latest possible day, `signed_before` the earliest, so a
  contract dated only "2015" matches `signed_after=2015-06-01`.
- **Visibility:** `/search` returns `excluded_undated` and a `reason`; `contract_types` is case-insensitive
  and an unknown value is a 422 listing valid ones. New rules for NON-COMPETITION / SERVICING: "Other" 6 → 1.
- **Not done:** several types per contract — titles contain company names ("…MEDICAL SUPPLY INC") that would add wrong types.

## D8 — Relevance threshold: built, but OFF by default (review #1) — 2026-11-25
- **Test:** 230 answerable + 270 no-answer within-contract questions (lawyers found no such clause), hybrid + rerank.
- **Without a threshold:** correct clause in top 5 for 0.835 of answerable questions; **0%** of no-answer
  questions come back empty — the review's problem, confirmed.

  | MIN_RERANK_SCORE | correct answer kept | answerable emptied | no-answer correctly empty |
  |---|---|---|---|
  | off | 0.835 | 0.000 | 0.000 |
  | -5.5 (best balance) | 0.509 | 0.313 | 0.807 |
  | -3.0 | 0.270 | 0.635 | 0.904 |
  | 0.0 | 0.109 | 0.870 | 0.970 |
- **Chosen:** `min_rerank_score = None` (off). Even the best cut-off throws away the right answer for about
  a third of answerable questions. The MiniLM cross-encoder (trained on web search) cannot tell "this contract
  has no such clause" from "this clause is worded differently".
- **Next:** let the LLM decide (`found: false` in `/answer`) or a legal-domain reranker, measured on the same
  no-answer questions. The mechanism stays available per deployment (`MIN_RERANK_SCORE=…` in `.env`).

## D9 — Reranking: keep it ON (closes D4's open item) — 2026-11-25
- **Evidence (dev, 25 contracts, 230 within-contract questions):**

  | mode | hit@1 | hit@5 (90% range) | MRR | corpus P@10 | corpus MRR |
  |---|---|---|---|---|---|
  | dense | 0.465 | 0.752 (0.70–0.80) | 0.586 | 0.340 | 0.513 |
  | BM25 | 0.326 | 0.617 (0.56–0.67) | 0.445 | 0.240 | 0.487 |
  | hybrid | 0.461 | 0.757 (0.70–0.80) | 0.591 | 0.355 | 0.623 |
  | dense + rerank | 0.561 | 0.843 (0.80–0.88) | 0.676 | 0.370 | 0.717 |
  | **hybrid + rerank** | **0.565** | 0.835 (0.80–0.87) | **0.677** | **0.420** | 0.687 |
  | *baseline: first 5 chunks* | | *0.078* | | | |
  | *baseline: 5 random chunks* | | *0.172* | | | |
- **Why:** reranking lifts hit@1 by ~10 points and hit@5 by ~8, beyond the hybrid range. Hybrid + rerank
  has the best corpus precision (the product's real setting). Filters: 0 violations.
- **Revises D4:** on this sample, hybrid and dense tie *within one contract* (0.461 vs 0.465 hit@1);
  hybrid's gain shows corpus-wide (MRR 0.623 vs 0.513). The 20-contract gap (0.505 vs 0.438) was partly sample noise.
- **Cost:** ~10× latency (measured under heavy memory pressure, so absolute ms are inflated).
- **Weakest categories (hit@5):** Non-Compete 0.50, Exclusivity 0.50, Change of Control 0.61.
  Worst questions are in `results/eval_search_dev_worst.csv`; one contract (MacroGenics collaboration
  agreement) misses on 3 categories — next error analysis.

## D10 — Heading guards in the clause chunker (review #4) — 2026-11-25
- **Checked the review's rules on all 510 contracts first:** "headings < 80 chars" would delete thousands of real
  inline headings ("4.1.4 Maintenance of the Rail Facility. Subject to…"); "numbers in sequence" fails because
  real numbering skips (5 → 7). Wrapped sentences starting with a number: 2 of 18,513 numbered lines.
- **Chosen (`chunking/clause.py`):** (1) skip a numbered line that continues a mid-sentence line; (2) titleless
  numbered clauses stay boundaries but are labelled by number ("3.1"); (3) ignore caps boilerplate
  (CONFIDENTIAL, EXECUTION VERSION, IN WITNESS WHEREOF) and caps lines repeated 3+ times (page headers).
- **Evidence:** 305 false headings removed (22,953 → 22,648); 7,170 sentence-labels replaced by numbers.
  Clause integrity on the dev sample: 0.99.

## D11 — Continuation chunks are common: 37% (review #6) — 2026-11-25
- **Evidence:** 1,049 of 2,849 chunks continue a section that was too long for one chunk. Some are real long
  clauses; some come from missed headings or table-of-contents lines taken as headings
  (e.g. "11.0 CONDEMNATION AND CASUALTY 18 11.1 C…"), which makes one "section" span pages.
- **Next:** run the section-path-only header test (`header_style=path`, in `--stage chunkers`), and skip TOC lines
  as headings. Embedder comparison (bge-small vs bge-base): not yet measured.
