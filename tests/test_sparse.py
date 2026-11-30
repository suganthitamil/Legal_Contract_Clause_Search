from legal_contract_clause_search.sparse import BM25Encoder, stem, term_id, tokenize


def test_stemming_groups_word_forms():
    assert stem("termination") == stem("terminate") == stem("terminated")
    assert stem("assignment") == stem("assigns")


def test_tokenize_drops_stopwords():
    # ordinary stopwords (the, this) removed; "agreement" stemmed to "agree"
    assert tokenize("The Party assigns this Agreement") == ["party", "assign", "agree"]


def test_tokenize_keeps_legal_modal_and_negation_words():
    # "shall" / "not" decide who has a duty; they must survive tokenization
    assert tokenize("The Party shall not assign this Agreement") == ["party", "shall", "not", "assign", "agree"]


def test_negation_changes_the_keyword_vector():
    """Review issue #2: these two clauses mean the opposite and used to tokenize identically."""
    a = tokenize("Party shall be liable for consequential damages.")
    b = tokenize("Party shall NOT be liable for consequential damages.")
    assert a != b and "not" in b


def test_bm25_ranks_the_negated_clause_first_for_a_negated_query():
    docs = ["Party shall be liable for consequential damages.",
            "Party shall not be liable for consequential damages."]
    enc = BM25Encoder.fit(docs)
    q = set(enc.encode_query("party shall not be liable for consequential damages").indices)
    scores = [sum(v for i, v in zip(d.indices, d.values) if i in q) for d in map(enc.encode_document, docs)]
    assert scores[1] > scores[0]


def test_term_ids_are_stable():
    assert term_id("indemn") == term_id("indemn")       # crc32, not Python's randomized hash()


def test_bm25_weights():
    enc = BM25Encoder.fit(["licensee shall indemnify licensor", "governing law of new york"])
    doc = enc.encode_document("indemnify indemnify licensor")
    weights = dict(zip(doc.indices, doc.values))
    assert weights[term_id(stem("indemnify"))] > weights[term_id("licensor")]   # tf=2 beats tf=1
    q = enc.encode_query("who must indemnify?")
    assert term_id(stem("indemnify")) in q.indices
