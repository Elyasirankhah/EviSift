import pytest

from evisift.evaluation.public_roles import RoleAbstract
from evisift.evaluation.role_baseline import (
    THRESHOLDS,
    assert_splits_disjoint,
    assert_train_only,
    build_field_rows,
    canonical_label,
    coda_label,
    choose_threshold,
    match_sentence_count,
    classification_report,
    example_text,
    select_dataset,
)

OBJECTIVE = "This paper proposes a new retrieval framework for scientific questions today."
METHODS = "We train a dense retriever on a benchmark corpus of scientific questions."
RESULTS = "We show that the model improves accuracy over the baseline system here."
BACKGROUND = "Prior work has studied ranking for many years in search systems overall."


def _paper(split: str = "dev") -> RoleAbstract:
    return RoleAbstract(
        paper_id=f"example:{split}",
        dataset="example",
        split=split,
        sentences=(
            (BACKGROUND, "background"),
            (OBJECTIVE, "objective"),
            (METHODS, "method"),
            (RESULTS, "result"),
        ),
    )


def _probs(correct: float, other: float) -> list[dict[str, float]]:
    return [
        {"objective": other, "methods": other, "results": other, "background": correct},
        {"objective": correct, "methods": other, "results": other, "background": other},
        {"objective": other, "methods": correct, "results": other, "background": other},
        {"objective": other, "methods": other, "results": correct, "background": other},
    ]


def test_canonical_labels_map_dataset_names():
    assert canonical_label("METHODS") == "methods"
    assert canonical_label("method") == "methods"
    assert canonical_label("result") == "results"
    assert canonical_label("conclusions") == "conclusions"
    assert canonical_label("other") == "other"
    with pytest.raises(ValueError):
        canonical_label("limitation")


def test_context_uses_only_neighboring_sentences():
    sentences = [BACKGROUND, OBJECTIVE, METHODS, RESULTS]
    assert example_text(sentences, 2, contextual=False) == METHODS
    context = example_text(sentences, 2, contextual=True)
    assert context == f"{OBJECTIVE} [SEP] {METHODS} [SEP] {RESULTS}"
    assert BACKGROUND not in example_text(sentences, 2, contextual=True)
    assert RESULTS not in example_text(sentences, 0, contextual=True)


def test_top1_quotes_the_exact_sentence_or_abstains():
    paper = _paper()
    kept = build_field_rows([paper], [_probs(0.42, 0.01)], 0.40, "top1", "example")
    by_field = {row["field"]: row for row in kept}
    assert by_field["research_objective"]["text"] == OBJECTIVE
    assert by_field["methods"]["passages"] == [METHODS]
    assert by_field["results"]["status"] == "supported"
    abstained = build_field_rows([paper], [_probs(0.42, 0.01)], 0.90, "top1", "example")
    assert all(row["status"] == "unknown" and row["passages"] == [] for row in abstained)


def test_all_policy_can_keep_more_than_one_exact_sentence():
    paper = _paper()
    probs = _probs(0.2, 0.01)
    probs[0]["methods"] = 0.6
    probs[2]["methods"] = 0.7
    rows = build_field_rows([paper], [probs], 0.5, "all", "example")
    methods = next(row for row in rows if row["field"] == "methods")
    assert methods["passages"] == [BACKGROUND, METHODS]


def test_threshold_search_stays_on_development_and_prefers_higher_ties():
    paper = _paper("dev")
    chosen = choose_threshold([paper], [_probs(0.42, 0.01)], "top1", "example")
    assert chosen["threshold"] == 0.40
    assert chosen["development"]["field_f1"] == 1.0

    leaked = RoleAbstract(
        paper.paper_id + ":test",
        paper.dataset,
        "test",
        paper.sentences,
    )
    with pytest.raises(RuntimeError):
        choose_threshold([leaked], [_probs(0.99, 0.01)], "top1", "example")


def test_wrong_high_probability_quote_loses_to_abstention():
    paper = _paper("dev")
    wrong = [
        {"objective": 0.8, "methods": 0.8, "results": 0.8},
        {"objective": 0.01, "methods": 0.01, "results": 0.01},
        {"objective": 0.01, "methods": 0.01, "results": 0.01},
        {"objective": 0.01, "methods": 0.01, "results": 0.01},
    ]
    chosen = choose_threshold([paper], [wrong], "top1", "example")
    assert chosen["threshold"] == THRESHOLDS[-1]
    assert chosen["development"]["accepted_fields"] == 0


def test_coda_mapping_is_fixed():
    assert coda_label("Purpose") == "objective"
    assert coda_label("finding") == "results"
    assert coda_label("Method") == "methods"
    with pytest.raises(ValueError):
        coda_label("conclusion")


def test_size_match_keeps_whole_abstracts():
    papers = [
        RoleAbstract(f"pubmed:{index}", "pubmed-200k-rct", "train", ((OBJECTIVE, "objective"), (METHODS, "methods")))
        for index in range(5)
    ]
    chosen = match_sentence_count(papers, 3, seed=0)
    assert len(chosen) == 2
    assert sum(len(paper.sentences) for paper in chosen) == 4
    assert match_sentence_count(papers, 3, seed=0)[0].paper_id == chosen[0].paper_id


def test_select_dataset_keeps_one_corpus():
    medical = RoleAbstract("pubmed:1", "pubmed-200k-rct", "train", ((OBJECTIVE, "objective"),))
    computing = RoleAbstract("csabstruct:train:0", "csabstruct", "train", ((METHODS, "method"),))
    assert select_dataset([medical, computing], "csabstruct") == [computing]
    with pytest.raises(RuntimeError):
        select_dataset([medical], "csabstruct")


def test_splits_used_for_fitting_must_be_training_and_disjoint():
    train = _paper("train")
    dev = _paper("dev")
    test = _paper("test")
    assert_splits_disjoint([train], [dev], [test])
    with pytest.raises(RuntimeError):
        assert_train_only([test])
    with pytest.raises(RuntimeError):
        assert_splits_disjoint([train], [train])


def test_sentence_macro_f1_ignores_labels_absent_from_gold():
    report = classification_report(
        ["objective", "methods", "results"],
        ["objective", "methods", "methods"],
        ["objective", "methods", "results", "other"],
    )
    assert report["accuracy"] == 0.6667
    assert report["macro_f1"] == 0.5556
    assert next(item for item in report["labels"] if item["label"] == "other")["support"] == 0
