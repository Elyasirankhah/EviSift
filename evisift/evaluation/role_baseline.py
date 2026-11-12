from __future__ import annotations

import random

from evisift.evaluation.public_roles import (
    SCORED_FIELDS,
    RoleAbstract,
    score_public_roles,
)

LABELS = ("background", "objective", "methods", "results", "conclusions", "other")
FIELD_CLASS = {
    "research_objective": "objective",
    "methods": "methods",
    "results": "results",
}
_CANONICAL = {
    "background": "background",
    "objective": "objective",
    "method": "methods",
    "methods": "methods",
    "result": "results",
    "results": "results",
    "conclusions": "conclusions",
    "other": "other",
}
# Five-point grid from 0.00 through 0.90. The search does not extend to 1,
# which would abstain on every finite probability.
THRESHOLDS = tuple(float(f"{index / 20:.2f}") for index in range(19))


# Fixed before any CODA-19 score is computed. Finding/Contribution is the
# CODA-19 name for the result-like aspect. It is not retuned after evaluation.
CODA_TO_ROLE = {
    "background": "background",
    "purpose": "objective",
    "method": "methods",
    "finding": "results",
    "finding/contribution": "results",
    "other": "other",
}


def coda_label(label: str) -> str:
    key = label.strip().lower()
    if key not in CODA_TO_ROLE:
        raise ValueError(f"Unrecognized CODA-19 label: {label}")
    return CODA_TO_ROLE[key]


def canonical_label(label: str) -> str:
    key = label.strip().lower()
    if key not in _CANONICAL:
        raise ValueError(f"Unrecognized sentence label: {label}")
    return _CANONICAL[key]


def example_text(sentences: list[str], index: int, contextual: bool, sep: str = "[SEP]") -> str:
    """Return one classifier input. Context is the previous and next sentence."""
    current = sentences[index]
    if not contextual:
        return current
    previous = sentences[index - 1] if index else ""
    following = sentences[index + 1] if index + 1 < len(sentences) else ""
    return f"{previous} {sep} {current} {sep} {following}"


def collect_examples(
    papers: list[RoleAbstract], contextual: bool, sep: str = "[SEP]"
) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    for paper in papers:
        sentences = [sentence for sentence, _label in paper.sentences]
        for index, (_sentence, label) in enumerate(paper.sentences):
            texts.append(example_text(sentences, index, contextual, sep))
            labels.append(canonical_label(label))
    return texts, labels


def assert_train_only(papers: list[RoleAbstract]) -> None:
    foreign = [paper.paper_id for paper in papers if paper.split != "train"]
    if foreign:
        raise RuntimeError(f"Training received a non-training abstract: {foreign[0]}")


def assert_dev_only(papers: list[RoleAbstract]) -> None:
    foreign = [paper.paper_id for paper in papers if paper.split != "dev"]
    if foreign:
        raise RuntimeError(f"Development selection received another split: {foreign[0]}")


def match_sentence_count(
    papers: list[RoleAbstract], target_sentences: int, seed: int
) -> list[RoleAbstract]:
    """Take a seeded prefix of whole abstracts until the sentence count reaches the target.

    Abstracts are not split, so the sample can exceed the target by the last abstract.
    """
    if target_sentences < 1:
        raise ValueError("target_sentences must be positive")
    ordered = list(papers)
    random.Random(seed).shuffle(ordered)
    chosen: list[RoleAbstract] = []
    count = 0
    for paper in ordered:
        if count >= target_sentences:
            break
        chosen.append(paper)
        count += len(paper.sentences)
    if count < target_sentences:
        raise RuntimeError("Not enough abstracts to match the target sentence count")
    return chosen


def select_dataset(papers: list[RoleAbstract], dataset: str) -> list[RoleAbstract]:
    """Keep one corpus. Training and threshold selection for a transfer run use this."""
    chosen = [paper for paper in papers if paper.dataset == dataset]
    if not chosen:
        raise RuntimeError(f"No abstracts for {dataset}")
    return chosen


def assert_splits_disjoint(*groups: list[RoleAbstract]) -> None:
    seen: dict[str, int] = {}
    for group_index, papers in enumerate(groups):
        for paper in papers:
            previous = seen.get(paper.paper_id)
            if previous is not None and previous != group_index:
                raise RuntimeError(f"Abstract {paper.paper_id} appears in two splits")
            seen[paper.paper_id] = group_index


def labels_present(papers: list[RoleAbstract]) -> list[str]:
    seen = {canonical_label(label) for paper in papers for _sentence, label in paper.sentences}
    present = [label for label in LABELS if label in seen]
    if not present:
        raise RuntimeError("Training abstracts have no sentence labels")
    return present


def _probability(distribution: dict[str, float], label: str) -> float:
    return float(distribution.get(label, 0.0))


def _passes(probability: float, threshold: float) -> bool:
    return probability + 1e-6 >= threshold


def build_field_rows(
    papers: list[RoleAbstract],
    probabilities: list[list[dict[str, float]]],
    threshold: float,
    policy: str,
    system: str,
) -> list[dict]:
    """Turn sentence probabilities into exact-quote field rows.

    top1 keeps the single most probable sentence for the field when it clears
    the threshold. all keeps every sentence that clears it. Neither row copies
    text from anywhere except that abstract's own sentences.
    """
    if policy not in {"top1", "all"}:
        raise ValueError(f"Unknown selection policy: {policy}")
    if len(papers) != len(probabilities):
        raise ValueError("Probabilities are not aligned with abstracts")
    rows: list[dict] = []
    for paper, sentence_probs in zip(papers, probabilities, strict=True):
        if len(sentence_probs) != len(paper.sentences):
            raise ValueError(f"Probabilities are not aligned with {paper.paper_id}")
        for field in SCORED_FIELDS:
            label = FIELD_CLASS[field]
            ranked = sorted(
                range(len(paper.sentences)),
                key=lambda index: (-_probability(sentence_probs[index], label), index),
            )
            if policy == "top1":
                chosen = ranked[:1]
                chosen = [
                    index
                    for index in chosen
                    if _passes(_probability(sentence_probs[index], label), threshold)
                ]
            else:
                chosen = [
                    index
                    for index in range(len(paper.sentences))
                    if _passes(_probability(sentence_probs[index], label), threshold)
                ]
            passages = [paper.sentences[index][0] for index in chosen]
            rows.append(
                {
                    "system": system,
                    "paper_id": paper.paper_id,
                    "dataset": paper.dataset,
                    "field": field,
                    "status": "supported" if passages else "unknown",
                    "text": passages[0] if passages else None,
                    "passages": passages,
                    "unit_indexes": list(chosen),
                    "decision": "supported" if passages else "left_unknown",
                    "reason": "role probability" if passages else "below threshold",
                }
            )
    return rows


def selection_score(summary: dict) -> float:
    """Field F1 for threshold search. Full abstention scores 0, same as a zero F1."""
    if summary.get("field_f1") is not None:
        return float(summary["field_f1"])
    if summary.get("accepted_fields", 0) == 0:
        return 0.0
    if summary.get("field_precision") == 0 or summary.get("field_recall") == 0:
        return 0.0
    return -1.0


def choose_threshold(
    papers: list[RoleAbstract],
    probabilities: list[list[dict[str, float]]],
    policy: str,
    system: str,
) -> dict:
    """Pick one threshold on development abstracts. Ties keep the higher threshold."""
    assert_dev_only(papers)
    best_threshold = THRESHOLDS[0]
    best_score = -1.0
    best_summary: dict | None = None
    for threshold in THRESHOLDS:
        rows = build_field_rows(papers, probabilities, threshold, policy, system)
        summary = score_public_roles(papers, rows, bootstrap_samples=0)[system]
        score = selection_score(summary)
        if score > best_score or (score == best_score and threshold > best_threshold):
            best_threshold = threshold
            best_score = score
            best_summary = summary
    if best_summary is None:
        raise RuntimeError("Threshold search did not score any development abstracts")
    return {
        "threshold": best_threshold,
        "selection_score": best_score,
        "development": best_summary,
    }


def classification_report(
    gold: list[str], predicted: list[str], labels: list[str]
) -> dict:
    if len(gold) != len(predicted):
        raise ValueError("Gold and predicted sentence labels differ in length")
    per_label = []
    f1_values = []
    for label in labels:
        true_positive = sum(item == label and guess == label for item, guess in zip(gold, predicted, strict=True))
        false_positive = sum(item != label and guess == label for item, guess in zip(gold, predicted, strict=True))
        support = sum(item == label for item in gold)
        precision = _ratio(true_positive, true_positive + false_positive)
        recall = _ratio(true_positive, support)
        f1 = _f1(precision, recall)
        if support:
            f1_values.append(0.0 if f1 is None else f1)
        per_label.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    correct = sum(item == guess for item, guess in zip(gold, predicted, strict=True))
    return {
        "sentences": len(gold),
        "accuracy": _ratio(correct, len(gold)),
        "macro_f1": round(sum(f1_values) / len(f1_values), 4) if f1_values else None,
        "labels": per_label,
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    if not denominator:
        return None
    return round(numerator / denominator, 4)


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or not precision + recall:
        return None
    return round(2 * precision * recall / (precision + recall), 4)
