"""Data shapes shared by every part of the system (pydantic models)."""

import uuid
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# Fixed namespace -> the same chunk_id always gives the same Qdrant point id,
# so re-running ingest overwrites points instead of duplicating them.
_POINT_NAMESPACE = uuid.UUID("6f1c2a52-6c1f-4f4e-9a52-6c6c1d1e7a01")


class Contract(BaseModel):
    doc_id: str
    title: str
    contract_type: str
    sign_date: date | None                  # earliest possible day (partial dates: start of the period)
    parties: list[str]
    text: str
    sign_date_end: date | None = None       # latest possible day; == sign_date for exact dates
    sign_date_precision: str | None = None  # "day" | "month" | "year" | None (unknown)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str                     # EXACT slice: contract.text[char_start:char_end]
    char_start: int
    char_end: int
    chunk_index: int
    section_path: str | None
    contract_type: str
    sign_date: date | None
    sign_date_end: date | None = None
    sign_date_precision: str | None = None
    title: str = ""
    chunker: str = ""
    token_count: int = 0
    embed_text: str = ""          # what we actually embed (text + optional context header)

    @property
    def point_id(self) -> str:
        return str(uuid.uuid5(_POINT_NAMESPACE, self.chunk_id))


SearchMode = Literal["dense", "sparse", "hybrid"]


class SearchFilters(BaseModel):
    """Metadata filters. Every field is optional: None means 'don't filter on this'."""

    contract_types: list[str] | None = Field(None, examples=[["License"]],
                                             description="Case-insensitive. Unknown values are rejected (422).")
    signed_after: date | None = Field(None, description="Inclusive. A partly known date (e.g. year only) matches "
                                      "if it COULD fall in the range. Contracts with no date are excluded; the "
                                      "response says how many.")
    signed_before: date | None = Field(None, description="Inclusive.")
    doc_ids: list[str] | None = Field(None, description="Restrict to specific contracts.")

    @field_validator("contract_types")
    @classmethod
    def _known_types(cls, v: list[str] | None) -> list[str] | None:
        if not v:
            return None
        from legal_contract_clause_search.loaders.cuad import normalize_contract_types  # avoid import cycle
        return normalize_contract_types(v)


class SearchRequest(SearchFilters):
    query: str = Field(min_length=1, examples=["termination for convenience"])
    top_k: int = Field(5, ge=1, le=50)
    mode: SearchMode | None = Field(None, description="dense | sparse | hybrid (default from settings)")
    rerank: bool | None = Field(None, description="Rerank candidates with a cross-encoder (default from settings)")
    max_per_contract: int | None = Field(None, ge=1, description="At most N chunks per contract")


class SearchHit(BaseModel):
    score: float
    chunk_id: str
    doc_id: str
    title: str
    contract_type: str
    sign_date: date | None
    section_path: str | None
    text: str
    char_start: int
    char_end: int
    retrieval_score: float | None = None   # score before reranking (if reranked)
    sign_date_end: date | None = None
    sign_date_precision: str | None = None


class SearchResponse(BaseModel):
    """Hits plus the facts a user needs to read an empty or short list correctly."""

    hits: list[SearchHit]
    no_match: bool = Field(description="True when nothing passed the filters / relevance threshold. "
                                       "Read this as 'no matching clause found', not as an error.")
    reason: str | None = Field(None, description="Why the list is empty or short, in plain words.")
    below_threshold: int = Field(0, description="Candidates dropped for scoring under min_rerank_score.")
    excluded_undated: int = Field(0, description="Contracts left out by a date filter because they have no "
                                                 "sign date at all (they might still be relevant).")


class Citation(BaseModel):
    hit_index: int                # 1-based position in `hits`
    cited_text: str
    doc_id: str
    title: str
    section_path: str | None


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    hits: list[SearchHit]
    model: str
    no_match: bool = False                 # retrieval found nothing relevant -> no LLM call was made
    excluded_undated: int = 0

