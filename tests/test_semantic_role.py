from evisift.extraction.semantic_role import apply_semantic_roles, classify_field
from evisift.schema import EvidenceSpan, FieldValue, PaperAnalysisRecord


def test_role_check_accepts_own_work_and_abstains_on_the_guide_examples():
    assert classify_field("research_objective", "We propose a retrieval framework for scientific abstracts.")[0] == "accept"
    assert classify_field(
        "limitations",
        "Prior approaches struggle with factual consistency when evidence is incomplete.",
    )[1] == "prior_work"
    assert classify_field(
        "results",
        "Our experiments demonstrate improved accuracy on the held-out benchmark.",
    )[0] == "accept"
    assert classify_field(
        "methods",
        "Large language models have recently attracted interest across scientific domains.",
    )[1] == "background"


def test_role_check_keeps_third_person_descriptions_of_the_papers_own_system():
    assert classify_field(
        "methods",
        "The framework employs a fine-tuned transformer with retrieval over the source documents.",
    )[0] == "accept"
    assert classify_field(
        "results",
        "The model achieves a playbook accuracy rate of 94.3% on the evaluation testbed.",
    )[0] == "accept"


def test_own_study_limitation_is_kept_and_a_literature_gap_is_not():
    assert classify_field(
        "limitations",
        "The accepted-answer error rate remains high for calculation-heavy questions.",
    )[0] == "accept"
    assert classify_field(
        "limitations",
        "The reported findings show promise, but they also reveal significant discrepancies among the models.",
    )[0] == "accept"
    assert classify_field(
        "limitations",
        "The combination of the two methods remains an unexplored area prior to this work.",
    )[1] == "literature_gap"


def test_counted_dataset_mention_can_support_the_data_field():
    outcome, reason = classify_field(
        "data",
        "The corpus contains 12,723 questions drawn from the medical board exams.",
    )
    assert outcome == "accept"
    assert reason == "role_supported"


def test_mixed_quote_abstains_rather_than_keeping_the_invalid_sentence():
    text = (
        "We propose a retrieval framework for scientific abstracts. "
        "Prior approaches struggle with factual consistency when evidence is incomplete."
    )
    outcome, reason = classify_field("research_objective", text)
    assert outcome == "abstain"
    assert reason == "prior_work"


def test_apply_semantic_roles_clears_only_the_failing_field():
    record = PaperAnalysisRecord(
        paper_id="W1",
        extractor="example",
        source_kind="abstract",
        extracted_at="2026-01-01T00:00:00Z",
        research_objective=FieldValue(
            text="We propose a retrieval framework for scientific abstracts.",
            evidence=[EvidenceSpan(passage="We propose a retrieval framework for scientific abstracts.")],
            status="supported",
        ),
        limitations=FieldValue(
            text="Prior approaches struggle with factual consistency when evidence is incomplete.",
            evidence=[EvidenceSpan(passage="Prior approaches struggle with factual consistency when evidence is incomplete.")],
            status="supported",
        ),
    )
    gated, audits = apply_semantic_roles(record)
    by_field = {audit.field_name: audit.decision for audit in audits}
    assert by_field["research_objective"] == "supported"
    assert by_field["limitations"] == "abstained"
    assert gated.research_objective.text
    assert gated.limitations.text is None
