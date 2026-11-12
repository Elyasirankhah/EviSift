import json
import zipfile

from evisift.evaluation.coda19 import load_coda_zip
from evisift.evaluation.public_roles import RoleAbstract
from evisift.evaluation.reliability import (
    collect_disagreements,
    disagreement_record,
    find_duplicate_abstracts,
    select_coverage,
    select_precision,
    unit_profile,
)

OBJECTIVE = "This paper proposes a new retrieval framework for scientific questions today."
METHODS = "We train a dense retriever on a benchmark corpus of scientific questions."
RESULTS = "We show that the model improves accuracy over the baseline system here."
BACKGROUND = "Prior work has studied ranking for many years in search systems overall."


def _paper(paper_id: str, dataset: str) -> RoleAbstract:
    return RoleAbstract(
        paper_id=paper_id,
        dataset=dataset,
        split="test",
        sentences=(
            (BACKGROUND, "background"),
            (OBJECTIVE, "objective"),
            (METHODS, "methods"),
            (RESULTS, "results"),
        ),
    )


def _point(threshold: float, coverage: float, precision: float, recall: float) -> dict:
    return {
        "threshold": threshold,
        "coverage": coverage,
        "field_precision": precision,
        "field_recall": recall,
    }


def test_unit_profile_counts_sentence_boundaries_and_labels():
    papers = [_paper("a", "example")]
    profile = unit_profile(papers)
    assert profile["abstracts"] == 1
    assert profile["units"] == 4
    assert profile["share_terminal_punctuation"] == 1.0
    assert profile["share_initial_lowercase"] == 0.0
    assert profile["label_counts"]["objective"] == 1
    assert profile["cues"]["objective"]["own_work"] == 1


def test_duplicate_finder_separates_within_and_across_groups():
    shared = _paper("left", "pubmed-200k-rct")
    copy = _paper("right", "coda-19")
    unique = RoleAbstract(
        paper_id="other",
        dataset="csabstruct",
        split="test",
        sentences=((OBJECTIVE, "objective"),),
    )
    repeat = _paper("left-again", "pubmed-200k-rct")
    report = find_duplicate_abstracts(
        {
            "pubmed-200k-rct:test": [shared, repeat],
            "coda-19:test": [copy],
            "csabstruct:test": [unique],
        }
    )
    assert report["within_group_duplicate_texts"] == {}
    assert report["cross_group_texts"]["coda-19:test | pubmed-200k-rct:test"] == 1
    assert "csabstruct:test" not in report["cross_group_texts"]


def test_within_group_duplicate_is_not_counted_as_cross_dataset():
    report = find_duplicate_abstracts({"pubmed-200k-rct:train": [_paper("a", "pubmed"), _paper("b", "pubmed")]})
    assert report["within_group_duplicate_texts"]["pubmed-200k-rct:train"] == 1
    assert report["cross_group_texts"] == {}


def test_coverage_tie_keeps_the_higher_threshold():
    points = [
        _point(0.40, 0.40, 0.9, 0.4),
        _point(0.80, 0.60, 0.9, 0.5),
    ]
    chosen = select_coverage(points, 0.50)
    assert chosen["threshold"] == 0.80


def test_precision_match_keeps_the_highest_recall_that_reaches_the_target():
    points = [
        _point(0.20, 0.9, 0.60, 0.95),
        _point(0.50, 0.6, 0.70, 0.80),
        _point(0.80, 0.3, 0.90, 0.40),
    ]
    choice = select_precision(points, 0.70)
    assert choice["reached"] is True
    assert choice["point"]["threshold"] == 0.50


def test_precision_match_reports_when_the_target_is_unreachable():
    choice = select_precision([_point(0.20, 1.0, 0.40, 0.90)], 0.70)
    assert choice["reached"] is False
    assert choice["closest"]["field_precision"] == 0.40


def test_disagreement_relations_follow_the_fixed_rubric():
    paper = RoleAbstract(
        paper_id="coda:1",
        dataset="coda-19",
        split="test",
        sentences=(
            ("background stays context", "background"),
            ("methods stay procedures", "methods"),
            ("other leftover text", "other"),
            ("results are reported here", "results"),
        ),
    )
    assert disagreement_record(paper, "research_objective", "background stays context")["relation"] == "definition_border"
    assert disagreement_record(paper, "results", "background stays context")["relation"] == "classification_error"
    assert disagreement_record(paper, "results", "other leftover text")["relation"] == "scheme_gap"
    fragment = disagreement_record(paper, "methods", "background stays context")
    assert fragment["terminal_punctuation"] is False


def test_disagreement_sample_includes_only_wrong_fills():
    paper = _paper("coda:1", "coda-19")
    probabilities = [
        {"objective": 0.1, "methods": 0.1, "results": 0.9, "background": 0.1},
        {"objective": 0.95, "methods": 0.01, "results": 0.01, "background": 0.01},
        {"objective": 0.01, "methods": 0.95, "results": 0.01, "background": 0.01},
        {"objective": 0.01, "methods": 0.01, "results": 0.2, "background": 0.01},
    ]
    report = collect_disagreements([paper], [probabilities], 0.5, sample_size=10, seed=0)
    assert report["wrong_fills"] == 1
    assert report["sample"][0]["field"] == "results"
    assert report["sample"][0]["relation"] == "classification_error"


def test_coda_zip_reader_skips_expert_labels(tmp_path):
    archive = tmp_path / "coda.zip"
    payload = {
        "paper_id": "abc",
        "metadata": {"coda_data_split": "test"},
        "abstract": [{"sentences": [[{"segment_text": "We measured the outcome in patients.", "crowd_label": "finding"}]]}],
    }
    expert = {
        "paper_id": "expert",
        "metadata": {"coda_data_split": "test"},
        "abstract": [{"sentences": [[{"segment_text": "Expert text should not load.", "crowd_label": "finding"}]]}],
    }
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("CODA19_v1_20200504/human_label/test/abc.json", json.dumps(payload))
        bundle.writestr("CODA19_v1_20200504/human_label/test/expert/expert.json", json.dumps(expert))
    papers = load_coda_zip(archive, "test")
    assert [paper.paper_id for paper in papers] == ["coda:abc"]
    assert papers[0].sentences[0][1] == "results"
