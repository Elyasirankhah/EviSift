from __future__ import annotations

from evisift.evaluation.public_roles import FIELD_LABELS, SCORED_FIELDS, RoleAbstract
from evisift.evaluation.role_baseline import build_field_rows


def outcomes_by_unit_id(
    papers: list[RoleAbstract],
    probabilities: list[list[dict[str, float]]],
    threshold: float,
) -> list[dict]:
    rows = build_field_rows(papers, probabilities, threshold, "top1", "identity")
    by_paper: dict[str, dict] = {}
    for row in rows:
        by_paper.setdefault(row["paper_id"], {})[row["field"]] = row
    return [_paper_outcome(paper, by_paper[paper.paper_id]) for paper in papers]


def correctness_changes(token_outcomes: list[dict], identity_outcomes: list[dict]) -> dict:
    """Count field decisions that differ when the quote is scored by unit index."""
    if len(token_outcomes) != len(identity_outcomes):
        raise ValueError("Token and identity outcomes are not aligned")
    changed = identity_only = token_only = slots = 0
    for token_paper, identity_paper in zip(token_outcomes, identity_outcomes, strict=True):
        for field in SCORED_FIELDS:
            slots += 1
            token_correct = bool(token_paper[field]["field_correct"])
            identity_correct = bool(identity_paper[field]["field_correct"])
            if token_correct == identity_correct:
                continue
            changed += 1
            if identity_correct:
                identity_only += 1
            else:
                token_only += 1
    return {
        "field_slots": slots,
        "changed": changed,
        "identity_only_correct": identity_only,
        "token_only_correct": token_only,
    }


def _paper_outcome(paper: RoleAbstract, fields: dict[str, dict]) -> dict:
    outcome: dict[str, dict] = {}
    for field, allowed in FIELD_LABELS.items():
        gold = [index for index, (_text, label) in enumerate(paper.sentences) if label in allowed]
        indexes = list(fields[field].get("unit_indexes") or [])
        if any(index < 0 or index >= len(paper.sentences) for index in indexes):
            raise ValueError(f"Unit index is outside {paper.paper_id}")
        labels = [paper.sentences[index][1] for index in indexes]
        correct = sum(label in allowed for label in labels)
        wrong = len(labels) - correct
        filled = bool(indexes)
        outcome[field] = {
            "gold_present": bool(gold),
            "gold_sentences": len(gold),
            "filled": filled,
            "field_correct": filled and correct > 0 and wrong == 0,
            "predicted_passages": len(indexes),
            "correct_passages": correct,
            "recovered_sentences": len({index for index in indexes if index in gold}),
        }
    return outcome
