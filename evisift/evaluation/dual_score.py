from __future__ import annotations

from collections import Counter

from evisift.evaluation.public_roles import FIELD_LABELS, SCORED_FIELDS, RoleAbstract
from evisift.evaluation.role_baseline import build_field_rows

_LABEL_FIELD = {
    "objective": "research_objective",
    "method": "methods",
    "methods": "methods",
    "result": "results",
    "results": "results",
}


def gold_coverage_profile(papers: list[RoleAbstract]) -> dict:
    """How often one quotation could cover every gold unit of a field."""
    counts = {field: Counter() for field in SCORED_FIELDS}
    for paper in papers:
        for field, allowed in FIELD_LABELS.items():
            gold = sum(label in allowed for _text, label in paper.sentences)
            if gold:
                counts[field][gold] += 1
    fields = {}
    for field, histogram in counts.items():
        present = sum(histogram.values())
        single = histogram[1]
        fields[field] = {
            "gold_fields": present,
            "single_unit_fields": single,
            "multi_unit_fields": present - single,
            "share_single_unit": _ratio(single, present),
            "unit_count_histogram": {str(count): histogram[count] for count in sorted(histogram)},
        }
    return {"abstracts": len(papers), "fields": fields}


def judge_quotations(
    papers: list[RoleAbstract],
    probabilities: list[list[dict[str, float]]],
    threshold: float,
) -> list[dict]:
    rows = build_field_rows(papers, probabilities, threshold, "top1", "dual")
    by_paper: dict[str, dict] = {}
    for row in rows:
        by_paper.setdefault(row["paper_id"], {})[row["field"]] = row
    return [_judge_paper(paper, by_paper[paper.paper_id]) for paper in papers]


def role_outcomes(judgments: list[dict]) -> list[dict]:
    return [_as_outcome(paper, "role_match") for paper in judgments]


def complete_outcomes(judgments: list[dict]) -> list[dict]:
    return [_as_outcome(paper, "complete") for paper in judgments]


def judgment_counts(judgments: list[dict]) -> dict:
    counts: Counter[str] = Counter()
    by_field: dict[str, Counter[str]] = {field: Counter() for field in SCORED_FIELDS}
    for paper in judgments:
        for field in SCORED_FIELDS:
            item = paper[field]
            if not item["gold_present"]:
                continue
            status = item["status"]
            counts[status] += 1
            by_field[field][status] += 1
    return {
        "gold_fields": sum(counts.values()),
        "statuses": dict(sorted(counts.items())),
        "fields": {field: dict(sorted(counter.items())) for field, counter in by_field.items()},
    }


def _judge_paper(paper: RoleAbstract, fields: dict[str, dict]) -> dict:
    judged: dict[str, dict] = {}
    for field, allowed in FIELD_LABELS.items():
        gold = [index for index, (_text, label) in enumerate(paper.sentences) if label in allowed]
        indexes = list(fields[field].get("unit_indexes") or [])
        if any(index < 0 or index >= len(paper.sentences) for index in indexes):
            raise ValueError(f"Unit index is outside {paper.paper_id}")
        quoted_fields = {_LABEL_FIELD.get(paper.sentences[index][1]) for index in indexes}
        recovered = {index for index in indexes if index in gold}
        role_match = bool(indexes) and recovered == set(indexes)
        complete = bool(gold) and recovered == set(gold)
        if not gold and not indexes:
            status = "no_gold"
        elif not gold:
            status = "filled_without_gold"
        elif not indexes:
            status = "abstained"
        elif complete:
            status = "complete"
        elif role_match:
            status = "partial"
        elif quoted_fields <= set(SCORED_FIELDS) and None not in quoted_fields:
            status = "wrong_field"
        else:
            status = "other_role"
        judged[field] = {
            "gold_present": bool(gold),
            "gold_sentences": len(gold),
            "filled": bool(indexes),
            "role_match": role_match,
            "complete": complete,
            "recovered_sentences": len(recovered),
            "status": status,
        }
    return judged


def _as_outcome(paper: dict, flag: str) -> dict:
    outcome = {}
    for field in SCORED_FIELDS:
        item = paper[field]
        correct = bool(item[flag])
        outcome[field] = {
            "gold_present": item["gold_present"],
            "gold_sentences": item["gold_sentences"],
            "filled": item["filled"],
            "field_correct": correct,
            "predicted_passages": int(item["filled"]),
            "correct_passages": int(correct),
            "recovered_sentences": item["recovered_sentences"] if correct else 0,
        }
    return outcome


def _ratio(numerator: int, denominator: int) -> float | None:
    if not denominator:
        return None
    return round(numerator / denominator, 4)
