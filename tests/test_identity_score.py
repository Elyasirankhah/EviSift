from evisift.evaluation.identity_score import correctness_changes, outcomes_by_unit_id
from evisift.evaluation.public_roles import RoleAbstract
from evisift.evaluation.reliability import outcomes_at_threshold, paired_differences
from evisift.evaluation.role_baseline import build_field_rows

BACKGROUND = "Patients improved after the treatment course."
RESULTS = "Patients improved after the treatment course in this hospitalized cohort."
METHODS = "We enrolled the cohort before the treatment course began."
OBJECTIVE = "This paper measures recovery after the treatment course in hospital."


def _paper() -> RoleAbstract:
    return RoleAbstract(
        paper_id="overlap",
        dataset="example",
        split="test",
        sentences=(
            (BACKGROUND, "background"),
            (OBJECTIVE, "objective"),
            (METHODS, "methods"),
            (RESULTS, "results"),
        ),
    )


def _probabilities() -> list[dict[str, float]]:
    return [
        {"background": 0.9, "objective": 0.01, "methods": 0.01, "results": 0.2},
        {"background": 0.01, "objective": 0.9, "methods": 0.01, "results": 0.01},
        {"background": 0.01, "objective": 0.01, "methods": 0.9, "results": 0.01},
        {"background": 0.01, "objective": 0.01, "methods": 0.01, "results": 0.9},
    ]


def _field(correct: bool) -> dict:
    return {
        "gold_present": True,
        "gold_sentences": 1,
        "filled": True,
        "field_correct": correct,
        "predicted_passages": 1,
        "correct_passages": int(correct),
        "recovered_sentences": int(correct),
    }


def _abstract(correct: bool) -> dict:
    return {field: _field(correct) for field in ("research_objective", "methods", "results")}


def test_rows_keep_the_selected_unit_index():
    rows = build_field_rows([_paper()], [_probabilities()], 0.5, "top1", "example")
    results = next(row for row in rows if row["field"] == "results")
    assert results["unit_indexes"] == [3]
    assert results["text"] == RESULTS


def test_unit_index_accepts_a_quote_that_token_overlap_rejects():
    paper = _paper()
    probabilities = [_probabilities()]
    token = outcomes_at_threshold([paper], probabilities, 0.5)
    identity = outcomes_by_unit_id([paper], probabilities, 0.5)
    assert token[0]["results"]["field_correct"] is False
    assert identity[0]["results"]["field_correct"] is True
    changes = correctness_changes(token, identity)
    assert changes["identity_only_correct"] >= 1
    assert changes["token_only_correct"] == 0


def _partial() -> dict:
    paper = _abstract(False)
    paper["research_objective"] = _field(True)
    return paper


def test_paired_bootstrap_uses_the_same_abstracts():
    stronger = [_abstract(True), _abstract(True)]
    weaker = [_partial(), _partial()]
    report = paired_differences(stronger, weaker, samples=40, seed=0)
    assert report["difference"]["field_f1"] > 0
    assert report["confidence_intervals"]["field_f1"]["low"] > 0
    tied = paired_differences(stronger, stronger, samples=20, seed=0)
    assert tied["difference"]["field_f1"] == 0.0
    assert tied["confidence_intervals"]["field_f1"] == {"low": 0.0, "high": 0.0}


def test_paired_bootstrap_rejects_unaligned_lists():
    try:
        paired_differences([_abstract(True)], [], samples=0, seed=0)
    except ValueError:
        return
    raise AssertionError("Unaligned abstracts were accepted")
