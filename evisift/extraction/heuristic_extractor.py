from __future__ import annotations

from evisift.lexicon import DATA_RE, LIMITATIONS_RE, METHODS_RE, OBJECTIVE_RE, RESULTS_RE
from evisift.schema import EvidenceSpan, FieldValue, PaperAnalysisRecord, SourceDocument
from evisift.textutil import split_sentences

_RULES = {
    "research_objective": OBJECTIVE_RE,
    "methods": METHODS_RE,
    "data": DATA_RE,
    "results": RESULTS_RE,
    "limitations": LIMITATIONS_RE,
}

_SECTION_PREFERENCE = {
    "research_objective": ("abstract", "introduction"),
    "methods": ("methods", "approach", "methodology"),
    "data": ("methods", "abstract"),
    "results": ("results", "experiments"),
    "limitations": ("limitations", "conclusion", "discussion"),
}


def _field_from_sentences(sentences: list[str], section: str | None) -> FieldValue:
    if not sentences:
        return FieldValue()
    evidence = [EvidenceSpan(section=section, page=None, passage=sentence) for sentence in sentences]
    return FieldValue(text=" ".join(sentences), evidence=evidence, status="supported")


class HeuristicExtractor:
    name = "heuristic"

    def extract(self, document: SourceDocument, extracted_at: str) -> PaperAnalysisRecord:
        record = PaperAnalysisRecord(
            paper_id=document.paper_id,
            extractor=self.name,
            source_kind=document.source_kind,
            extracted_at=extracted_at,
        )
        for field_name, pattern in _RULES.items():
            preferred = _SECTION_PREFERENCE[field_name]
            section_name = next((name for name in preferred if document.sections.get(name)), None)
            if section_name:
                pool = split_sentences(document.sections[section_name])
                label = section_name
            else:
                pool = split_sentences(document.text)
                label = "abstract" if document.source_kind == "abstract" else "body"
            matched = [sentence for sentence in pool if pattern.search(sentence)]
            setattr(record, field_name, _field_from_sentences(matched[:3], label))
        return record
