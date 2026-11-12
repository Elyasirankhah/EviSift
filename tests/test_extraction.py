from evisift.extraction.heuristic_extractor import HeuristicExtractor
from evisift.extraction.qwen_extractor import QwenExtractor, parse_model_json
from evisift.extraction.verify_evidence import verify_field, verify_record
from evisift.schema import EvidenceSpan, FieldValue, SourceDocument
from tests.conftest import SAMPLE_ABSTRACT


class _Scripted:
    def __init__(self, text: str) -> None:
        self.text = text

    def complete(self, system: str, user: str) -> str:
        return self.text


def _document() -> SourceDocument:
    return SourceDocument(
        paper_id="https://openalex.org/W1",
        title="Benchmarking retrieval-augmented generation",
        text=SAMPLE_ABSTRACT,
        source_kind="abstract",
        sections={"abstract": SAMPLE_ABSTRACT},
    )


def test_heuristic_fields_are_copied_from_the_abstract():
    record = HeuristicExtractor().extract(_document(), "2026-01-01T00:00:00Z")
    verified, audits = verify_record(record, SAMPLE_ABSTRACT)
    decisions = {audit.field_name: audit.decision for audit in audits}
    assert decisions["research_objective"] == "supported"
    assert decisions["methods"] == "supported"
    assert decisions["results"] == "supported"
    assert decisions["limitations"] == "supported"
    assert "outperforms BM25" in (verified.results.text or "")
    assert all(audit.decision != "rejected" for audit in audits)


def test_verifier_drops_invented_results():
    field = FieldValue(
        text="The model achieved perfect accuracy on every hidden dataset.",
        evidence=[EvidenceSpan(passage="This sentence was never written in the paper itself today.")],
        status="supported",
    )
    cleaned, audit = verify_field("results", field, SAMPLE_ABSTRACT, "W1", "qwen")
    assert cleaned.text is None
    assert cleaned.status == "unknown"
    assert audit.decision == "rejected"


def test_qwen_json_is_verified_against_the_source():
    passage = "We show that the dense retriever outperforms BM25 on the faithfulness score."
    payload = {
        "research_objective": {"text": None, "passages": []},
        "methods": {"text": None, "passages": []},
        "data": {"text": None, "passages": []},
        "results": {"text": passage, "passages": [{"section": "abstract", "page": None, "passage": passage}]},
        "limitations": {
            "text": "The paper proves the method works for every clinical task.",
            "passages": [{"section": "abstract", "page": None, "passage": "The paper proves the method works for every clinical task."}],
        },
    }
    extractor = QwenExtractor(client=_Scripted("<think>draft</think>" + __import__("json").dumps(payload)))
    verified, audits = verify_record(extractor.extract(_document(), "2026-01-01T00:00:00Z"), SAMPLE_ABSTRACT)
    by_field = {audit.field_name: audit.decision for audit in audits}
    assert by_field["results"] == "supported"
    assert by_field["limitations"] == "rejected"
    assert verified.limitations.text is None
    assert parse_model_json('prefix {"results": {"text": null, "passages": []}} suffix')["results"]["text"] is None
