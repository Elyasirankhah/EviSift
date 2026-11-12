from __future__ import annotations

from evisift.schema import ANALYSIS_FIELDS, FieldValue, PaperAnalysisRecord, VerificationAudit
from evisift.textutil import normalize_ws, token_f1

_MIN_PASSAGE = 40
_MIN_OVERLAP = 0.34


def _supported_passages(field: FieldValue, source: str) -> list[str]:
    normalized_source = normalize_ws(source).lower()
    kept: list[str] = []
    for span in field.evidence:
        passage = normalize_ws(span.passage).lower()
        if len(passage) < _MIN_PASSAGE:
            continue
        if passage in normalized_source:
            kept.append(passage)
    return kept


def verify_field(
    field_name: str,
    field: FieldValue,
    source: str,
    paper_id: str,
    extractor: str,
) -> tuple[FieldValue, VerificationAudit]:
    if not field.text:
        return FieldValue(), VerificationAudit(
            paper_id=paper_id,
            extractor=extractor,
            field_name=field_name,
            decision="left_unknown",
            reason="Extractor left the field empty",
        )
    passages = _supported_passages(field, source)
    blob = " ".join(passages)
    text_ok = bool(passages) and (
        normalize_ws(field.text).lower() in blob or token_f1(field.text, blob) >= _MIN_OVERLAP
    )
    if text_ok:
        kept = FieldValue(text=field.text, evidence=field.evidence, status="supported")
        return kept, VerificationAudit(
            paper_id=paper_id,
            extractor=extractor,
            field_name=field_name,
            decision="supported",
            reason="Passage is present in the source and overlaps the field text",
        )
    return FieldValue(), VerificationAudit(
        paper_id=paper_id,
        extractor=extractor,
        field_name=field_name,
        decision="rejected",
        reason="Field text or evidence passage is not supported by the source",
    )


def verify_record(record: PaperAnalysisRecord, source: str) -> tuple[PaperAnalysisRecord, list[VerificationAudit]]:
    verified = record.model_copy(deep=True)
    audits: list[VerificationAudit] = []
    for field_name in ANALYSIS_FIELDS:
        checked, audit = verify_field(
            field_name,
            getattr(record, field_name),
            source,
            record.paper_id,
            record.extractor,
        )
        setattr(verified, field_name, checked)
        audits.append(audit)
    return verified, audits
