from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

FieldStatus = Literal["supported", "unknown", "unsupported"]
SourceKind = Literal["abstract", "fulltext"]


class EvidenceSpan(BaseModel):
    section: str | None = None
    page: int | None = None
    passage: str


class FieldValue(BaseModel):
    text: str | None = None
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    status: FieldStatus = "unknown"


class WorkRecord(BaseModel):
    openalex_id: str
    doi: str | None = None
    title: str
    publication_year: int | None = None
    publication_date: str | None = None
    work_type: str | None = None
    language: str | None = None
    cited_by_count: int = 0
    fwci: float | None = None
    citation_percentile: float | None = None
    is_top_1_percent: bool | None = None
    is_top_10_percent: bool | None = None
    citation_history_json: str = "[]"
    authors_json: str = "[]"
    author_count: int = 0
    institutions_json: str = "[]"
    institution_count: int = 0
    countries_json: str = "[]"
    country_count: int = 0
    source_name: str | None = None
    source_type: str | None = None
    is_oa: bool = False
    oa_status: str | None = None
    oa_url: str | None = None
    pdf_url: str | None = None
    primary_topic_id: str | None = None
    primary_topic: str | None = None
    field: str | None = None
    subfield: str | None = None
    domain: str | None = None
    topics_json: str = "[]"
    abstract: str | None = None
    referenced_works_count: int | None = None
    is_retracted: bool = False
    query_labels: str = ""
    title_key: str = ""


class SliceStat(BaseModel):
    label: str
    publication_year: int
    available_count: int
    retrieved_count: int

    @property
    def capped(self) -> bool:
        return self.retrieved_count < self.available_count


class SourceDocument(BaseModel):
    paper_id: str
    title: str
    text: str
    source_kind: SourceKind
    sections: dict[str, str] = Field(default_factory=dict)


class PaperAnalysisRecord(BaseModel):
    paper_id: str
    extractor: str
    source_kind: SourceKind
    research_objective: FieldValue = Field(default_factory=FieldValue)
    methods: FieldValue = Field(default_factory=FieldValue)
    data: FieldValue = Field(default_factory=FieldValue)
    results: FieldValue = Field(default_factory=FieldValue)
    limitations: FieldValue = Field(default_factory=FieldValue)
    extracted_at: str


class VerificationAudit(BaseModel):
    paper_id: str
    extractor: str
    field_name: str
    decision: Literal["supported", "rejected", "left_unknown", "abstained"]
    reason: str


ANALYSIS_FIELDS = (
    "research_objective",
    "methods",
    "data",
    "results",
    "limitations",
)

WORK_COLUMNS: list[tuple[str, str]] = [
    ("openalex_id", "VARCHAR"),
    ("doi", "VARCHAR"),
    ("title", "VARCHAR"),
    ("publication_year", "INTEGER"),
    ("publication_date", "VARCHAR"),
    ("work_type", "VARCHAR"),
    ("language", "VARCHAR"),
    ("cited_by_count", "INTEGER"),
    ("fwci", "DOUBLE"),
    ("citation_percentile", "DOUBLE"),
    ("is_top_1_percent", "BOOLEAN"),
    ("is_top_10_percent", "BOOLEAN"),
    ("citation_history_json", "VARCHAR"),
    ("authors_json", "VARCHAR"),
    ("author_count", "INTEGER"),
    ("institutions_json", "VARCHAR"),
    ("institution_count", "INTEGER"),
    ("countries_json", "VARCHAR"),
    ("country_count", "INTEGER"),
    ("source_name", "VARCHAR"),
    ("source_type", "VARCHAR"),
    ("is_oa", "BOOLEAN"),
    ("oa_status", "VARCHAR"),
    ("oa_url", "VARCHAR"),
    ("pdf_url", "VARCHAR"),
    ("primary_topic_id", "VARCHAR"),
    ("primary_topic", "VARCHAR"),
    ("field", "VARCHAR"),
    ("subfield", "VARCHAR"),
    ("domain", "VARCHAR"),
    ("topics_json", "VARCHAR"),
    ("abstract", "VARCHAR"),
    ("referenced_works_count", "INTEGER"),
    ("is_retracted", "BOOLEAN"),
    ("query_labels", "VARCHAR"),
    ("title_key", "VARCHAR"),
]
