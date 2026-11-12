from evisift.evaluation.clean_splits import (
    fingerprints,
    gold_quote_census,
    harmonized_sentences,
    rejection_reason,
    without_overlap,
)
from evisift.evaluation.public_roles import RoleAbstract

OBJECTIVE = "This paper proposes a new retrieval framework for scientific questions today."
METHODS = "We train a dense retriever on a benchmark corpus of scientific questions."
RESULTS = "Patients improved after the treatment course in this hospitalized cohort."
BACKGROUND = "Patients improved after the treatment course."


def _paper(paper_id: str, sentences) -> RoleAbstract:
    return RoleAbstract(paper_id=paper_id, dataset="example", split="test", sentences=tuple(sentences))


def test_overlap_removal_keeps_only_unshared_abstracts():
    leaked = _paper("leaked", ((OBJECTIVE, "objective"),))
    clean = _paper("clean", ((METHODS, "methods"),))
    train = _paper("train-copy", ((OBJECTIVE, "objective"),))
    kept = without_overlap([leaked, clean], fingerprints([train]))
    assert [paper.paper_id for paper in kept] == ["clean"]


def test_mixed_coda_sentences_are_excluded_without_a_new_label():
    groups = [
        [("Purpose of the study was stated here.", "objective"), ("It enrolled adults.", "methods")],
        [("We measured the primary outcome.", "results"), ("The difference was large.", "results")],
    ]
    kept, mixed = harmonized_sentences(groups)
    assert mixed == 1
    assert kept == (("We measured the primary outcome. The difference was large.", "results"),)


def test_short_correct_quote_fails_the_character_rule():
    paper = _paper("short", (("Results rose.", "results"),))
    assert rejection_reason(paper, "results", "Results rose.") == "passage_shorter_than_15_characters"


def test_token_overlap_with_another_role_rejects_a_correct_quote():
    paper = _paper("overlap", ((BACKGROUND, "background"), (RESULTS, "results")))
    assert rejection_reason(paper, "results", RESULTS) == "token_overlap_with_other_label"


def test_gold_quote_census_counts_rule_failures_without_a_model():
    paper = _paper("overlap", ((BACKGROUND, "background"), (RESULTS, "results"), (METHODS, "methods")))
    census = gold_quote_census([paper])
    assert census["quotes"] == 2
    assert census["reasons"]["token_overlap_with_other_label"] == 1
    assert census["reasons"]["accepted"] == 1
