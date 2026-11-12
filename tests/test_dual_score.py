from evisift.evaluation.dual_score import (
    complete_outcomes,
    gold_coverage_profile,
    judge_quotations,
    judgment_counts,
    role_outcomes,
)
from evisift.evaluation.public_roles import RoleAbstract, _summarize

RESULTS_A = "Patients improved after the treatment course in this hospitalized cohort."
RESULTS_B = "The confidence interval excluded the prespecified margin in this trial."
METHODS = "We enrolled the cohort before the treatment course began today."
OBJECTIVE = "This paper measures recovery after the treatment course in hospital."


def _paper() -> RoleAbstract:
    return RoleAbstract(
        paper_id="dual",
        dataset="example",
        split="test",
        sentences=(
            (OBJECTIVE, "objective"),
            (METHODS, "methods"),
            (RESULTS_A, "results"),
            (RESULTS_B, "results"),
        ),
    )


def _probabilities() -> list[dict[str, float]]:
    return [
        {"objective": 0.9, "methods": 0.01, "results": 0.01},
        {"objective": 0.01, "methods": 0.2, "results": 0.01},
        {"objective": 0.01, "methods": 0.9, "results": 0.9},
        {"objective": 0.01, "methods": 0.01, "results": 0.2},
    ]


def test_one_quotation_cannot_complete_a_multi_unit_field():
    profile = gold_coverage_profile([_paper()])
    assert profile["fields"]["results"]["multi_unit_fields"] == 1
    assert profile["fields"]["research_objective"]["single_unit_fields"] == 1
    judgments = judge_quotations([_paper()], [_probabilities()], 0.5)
    assert judgments[0]["research_objective"]["status"] == "complete"
    assert judgments[0]["results"]["status"] == "partial"
    assert judgments[0]["methods"]["status"] == "wrong_field"
    counts = judgment_counts(judgments)
    assert counts["statuses"]["complete"] == 1
    assert counts["statuses"]["partial"] == 1
    assert counts["statuses"]["wrong_field"] == 1


def test_a_quote_on_a_field_with_no_gold_is_not_a_gold_error():
    paper = RoleAbstract(
        paper_id="empty-results",
        dataset="example",
        split="test",
        sentences=((OBJECTIVE, "objective"),),
    )
    probabilities = [[{"objective": 0.1, "methods": 0.1, "results": 0.9}]]
    judged = judge_quotations([paper], probabilities, 0.5)[0]
    assert judged["results"]["status"] == "filled_without_gold"
    assert judgment_counts([judged])["gold_fields"] == 1


def test_complete_score_is_stricter_than_role_match():
    judgments = judge_quotations([_paper()], [_probabilities()], 0.5)
    role = _summarize(role_outcomes(judgments))
    complete = _summarize(complete_outcomes(judgments))
    assert role["field_recall"] > complete["field_recall"]
    assert complete["correct_fields"] == 1
