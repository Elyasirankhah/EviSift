from __future__ import annotations

from collections import Counter

from evisift.evaluation.public_roles import (
    FIELD_LABELS,
    RoleAbstract,
    _matching_indexes,
    paper_outcomes,
)
from evisift.evaluation.reliability import abstract_fingerprint
from evisift.evaluation.role_baseline import build_field_rows
from evisift.textutil import normalize_ws, token_f1

_MATCH = 0.5


def fingerprints(papers: list[RoleAbstract]) -> set[str]:
    return {abstract_fingerprint(paper) for paper in papers}


def without_overlap(papers: list[RoleAbstract], blocked: set[str]) -> list[RoleAbstract]:
    """Drop abstracts whose text appears in another split. Order is preserved."""
    return [paper for paper in papers if abstract_fingerprint(paper) not in blocked]


def overlap_ids(papers: list[RoleAbstract], blocked: set[str]) -> list[str]:
    return [paper.paper_id for paper in papers if abstract_fingerprint(paper) in blocked]


def harmonized_sentences(groups: list[list[tuple[str, str]]]) -> tuple[tuple[tuple[str, str], ...], int]:
    """Join segments into a sentence only when they already share one label.

    A sentence with two or more roles is excluded. Its segments are not
    assigned a compromise label.
    """
    kept: list[tuple[str, str]] = []
    mixed = 0
    for segments in groups:
        if not segments:
            continue
        labels = {label for _text, label in segments}
        if len(labels) != 1:
            mixed += 1
            continue
        text = normalize_ws(" ".join(text for text, _label in segments))
        if text:
            kept.append((text, next(iter(labels))))
    return tuple(kept), mixed


def rejection_reason(paper: RoleAbstract, field: str, passage: str) -> str:
    """Why a quote of a unit fails the field rule, including a quote of a correct role.

    The field rule rejects the quote when any aligned unit has a different
    label, or when the quote is shorter than 15 characters and therefore
    aligns to nothing.
    """
    allowed = FIELD_LABELS[field]
    norm = normalize_ws(passage).lower()
    if len(norm) < 15:
        return "passage_shorter_than_15_characters"
    hits = _matching_indexes(passage, paper.sentences)
    if not hits:
        return "no_alignment"
    labels = {paper.sentences[index][1] for index in hits}
    if labels <= allowed:
        return "accepted"
    extra_modes: set[str] = set()
    for index in hits:
        text, label = paper.sentences[index]
        if label in allowed:
            continue
        gold = normalize_ws(text).lower()
        if token_f1(norm, gold) >= _MATCH:
            extra_modes.add("token_overlap_with_other_label")
        elif len(gold) >= 40 and (gold in norm or norm in gold):
            extra_modes.add("containment_of_other_label")
        else:
            extra_modes.add("other_label_alignment")
    if "token_overlap_with_other_label" in extra_modes:
        return "token_overlap_with_other_label"
    if "containment_of_other_label" in extra_modes:
        return "containment_of_other_label"
    return "other_label_alignment"


def gold_quote_census(papers: list[RoleAbstract]) -> dict:
    """Quote every gold role unit and record whether the field rule accepts it.

    This does not use a model. It measures the rule on the labeled units themselves.
    """
    counts: Counter[str] = Counter()
    examples: list[dict] = []
    for paper in papers:
        for field, allowed in FIELD_LABELS.items():
            for text, label in paper.sentences:
                if label not in allowed:
                    continue
                reason = rejection_reason(paper, field, text)
                counts[reason] += 1
                if reason != "accepted" and len(examples) < 12:
                    examples.append(
                        {
                            "paper_id": paper.paper_id,
                            "field": field,
                            "reason": reason,
                            "quoted": text,
                            "units": [
                                {"text": unit, "label": unit_label} for unit, unit_label in paper.sentences
                            ],
                        }
                    )
    return {"quotes": sum(counts.values()), "reasons": dict(sorted(counts.items())), "examples": examples}


def same_label_rejection_counts(
    papers: list[RoleAbstract],
    probabilities: list[list[dict[str, float]]],
    threshold: float,
) -> dict:
    """Classify model quotes whose own unit has the requested role but fail the field rule."""
    rows = build_field_rows(papers, probabilities, threshold, "top1", "diagnostic")
    by_paper: dict[str, dict] = {}
    for row in rows:
        by_paper.setdefault(row["paper_id"], {})[row["field"]] = row
    counts: Counter[str] = Counter()
    examples: list[dict] = []
    for paper in papers:
        outcomes = paper_outcomes(paper, by_paper[paper.paper_id])
        for field in FIELD_LABELS:
            item = outcomes[field]
            row = by_paper[paper.paper_id][field]
            if not item["filled"] or item["field_correct"]:
                continue
            passage = row["passages"][0]
            exact = [
                (text, label)
                for text, label in paper.sentences
                if normalize_ws(text) == normalize_ws(passage)
            ]
            if not exact:
                continue
            labels = {label for _text, label in exact}
            requested = next(iter(FIELD_LABELS[field]))
            if labels != {requested} and not labels <= FIELD_LABELS[field]:
                continue
            reason = rejection_reason(paper, field, passage)
            if reason == "accepted":
                continue
            counts[reason] += 1
            if len(examples) < 8:
                examples.append({"paper_id": paper.paper_id, "field": field, "reason": reason, "quoted": passage})
    return {"rejections": sum(counts.values()), "reasons": dict(sorted(counts.items())), "examples": examples}
