import pytest

from evisift.evaluation.public_roles import RoleAbstract, score_public_roles
from evisift.evaluation.unit_labels import (
    abstain_field_rows,
    field_rows_from_labels,
    parse_unit_labels,
    user_prompt,
)


def _paper() -> RoleAbstract:
    return RoleAbstract(
        paper_id="p",
        dataset="csabstruct",
        split="test",
        sentences=(
            ("Earlier studies framed this task as classification.", "background"),
            ("The objective is to recover the role of each sentence.", "objective"),
            ("We train a classifier on the official training split.", "methods"),
            ("Held out accuracy rises under the locked threshold.", "results"),
        ),
    )


def test_prompt_numbers_every_unit():
    text = user_prompt(["one", "two"])
    assert "[0] one" in text
    assert "[1] two" in text


def test_parse_object_and_string_forms():
    assert parse_unit_labels(
        '{"labels": [{"index": 1, "label": "method"}, {"index": "0", "label": "goal"}]}',
        2,
    ) == ["objective", "methods"]
    assert parse_unit_labels('{"labels": ["background", "results"]}', 2) == ["background", "results"]


def test_parse_rejects_gaps_and_unknown_labels():
    with pytest.raises(ValueError):
        parse_unit_labels('{"labels": [{"index": 0, "label": "methods"}]}', 2)
    with pytest.raises(ValueError):
        parse_unit_labels('{"labels": ["invented"]}', 1)


def test_first_matching_unit_scores_as_a_correct_field():
    paper = _paper()
    rows = field_rows_from_labels(
        paper, ["background", "objective", "methods", "results"], "llm"
    )
    summary = score_public_roles([paper], rows, bootstrap_samples=0)["llm"]
    assert summary["field_f1"] == 1.0
    missed = field_rows_from_labels(paper, ["other", "other", "other", "other"], "llm")
    empty = score_public_roles([paper], missed, bootstrap_samples=0)["llm"]
    assert empty["accepted_fields"] == 0
    abstained = score_public_roles([paper], abstain_field_rows(paper, "llm"), bootstrap_samples=0)["llm"]
    assert abstained["accepted_fields"] == 0
