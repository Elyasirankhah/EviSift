from __future__ import annotations

from evisift.schema import WorkRecord
from evisift.textutil import title_key


def work(
    openalex_id: str,
    title: str,
    *,
    year: int = 2024,
    cites: int = 3,
    doi: str | None = None,
    work_type: str = "article",
    abstract: str | None = None,
    field: str = "Computer science",
    topic: str = "Retrieval-augmented generation",
    label: str = "rag",
    authors: int = 2,
    oa: bool = True,
) -> WorkRecord:
    return WorkRecord(
        openalex_id=openalex_id,
        doi=doi,
        title=title,
        publication_year=year,
        publication_date=f"{year}-01-01",
        work_type=work_type,
        language="en",
        cited_by_count=cites,
        fwci=1.2,
        citation_percentile=0.5,
        is_top_1_percent=False,
        is_top_10_percent=cites > 50,
        authors_json="[]",
        author_count=authors,
        institutions_json="[]",
        institution_count=1,
        countries_json='["US"]',
        country_count=1,
        source_name="Findings of ACL",
        is_oa=oa,
        oa_status="gold" if oa else "closed",
        primary_topic=topic,
        field=field,
        subfield="Artificial intelligence",
        domain="Physical sciences",
        abstract=abstract,
        query_labels=label,
        title_key=title_key(title),
    )


SAMPLE_ABSTRACT = (
    "This paper investigates how retrieval-augmented generation changes factual accuracy in medical answers. "
    "We evaluate a dense retriever and a BM25 baseline on a benchmark dataset of 500 questions. "
    "We show that the dense retriever outperforms BM25 on the faithfulness score. "
    "A limitation is that the study cannot measure open-domain web retrieval."
)
