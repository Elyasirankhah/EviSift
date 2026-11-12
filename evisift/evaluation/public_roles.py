from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass

from evisift.textutil import normalize_ws, split_sentences, token_f1

SCORED_FIELDS = ("research_objective", "methods", "results")
FIELD_LABELS = {
    "research_objective": frozenset({"objective"}),
    "methods": frozenset({"methods", "method"}),
    "results": frozenset({"results", "result"}),
}
_MATCH = 0.5


@dataclass(frozen=True)
class RoleAbstract:
    paper_id: str
    dataset: str
    split: str
    sentences: tuple[tuple[str, str], ...]

    @property
    def text(self) -> str:
        return normalize_ws(" ".join(sentence for sentence, _label in self.sentences))


def parse_pubmed(text: str, split: str) -> list[RoleAbstract]:
    papers: list[RoleAbstract] = []
    current_id: str | None = None
    sentences: list[tuple[str, str]] = []

    def flush() -> None:
        nonlocal current_id, sentences
        if current_id is None:
            return
        papers.append(
            RoleAbstract(
                paper_id=f"pubmed:{current_id}",
                dataset="pubmed-200k-rct",
                split=split,
                sentences=tuple(sentences),
            )
        )
        current_id = None
        sentences = []

    for line in text.splitlines():
        if line.startswith("###"):
            flush()
            current_id = line[3:].strip()
            sentences = []
            continue
        if current_id is None or "\t" not in line:
            continue
        label, sentence = line.split("\t", 1)
        sentence = sentence.strip()
        if sentence:
            sentences.append((sentence, label.strip().lower()))
    flush()
    return [paper for paper in papers if paper.sentences]


def parse_csabstruct(text: str, split: str) -> list[RoleAbstract]:
    papers: list[RoleAbstract] = []
    for index, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        raw_sentences = row.get("sentences") or []
        raw_labels = row.get("labels") or []
        if len(raw_sentences) != len(raw_labels) or not raw_sentences:
            continue
        sentences = tuple(
            (str(sentence).strip(), str(label).strip().lower())
            for sentence, label in zip(raw_sentences, raw_labels, strict=True)
            if str(sentence).strip()
        )
        if not sentences:
            continue
        papers.append(
            RoleAbstract(
                paper_id=f"csabstruct:{split}:{index}",
                dataset="csabstruct",
                split=split,
                sentences=sentences,
            )
        )
    return papers


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matching_indexes(passage: str, sentences: tuple[tuple[str, str], ...]) -> list[int]:
    norm = normalize_ws(passage).lower()
    if len(norm) < 15:
        return []
    hits: list[int] = []
    for index, (text, _label) in enumerate(sentences):
        gold = normalize_ws(text).lower()
        if token_f1(norm, gold) >= _MATCH:
            hits.append(index)
            continue
        if len(gold) >= 40 and (gold in norm or norm in gold):
            hits.append(index)
    return hits


def _passages(row: dict) -> list[str]:
    passages = [normalize_ws(str(item)) for item in row.get("passages") or [] if str(item).strip()]
    if passages:
        return passages
    if row.get("text"):
        return split_sentences(str(row["text"]))
    return []


def _filled(row: dict | None) -> bool:
    return bool(row and row.get("status") == "supported" and row.get("text") and _passages(row))


def paper_outcomes(paper: RoleAbstract, fields: dict[str, dict]) -> dict[str, dict]:
    outcomes: dict[str, dict] = {}
    for field, allowed in FIELD_LABELS.items():
        gold = [index for index, (_text, label) in enumerate(paper.sentences) if label in allowed]
        row = fields.get(field)
        filled = _filled(row)
        correct_passages = 0
        wrong_passages = 0
        unmatched_passages = 0
        recovered: set[int] = set()
        if filled and row is not None:
            for passage in _passages(row):
                hits = _matching_indexes(passage, paper.sentences)
                if not hits:
                    unmatched_passages += 1
                    continue
                labels = {paper.sentences[index][1] for index in hits}
                if labels <= allowed:
                    correct_passages += 1
                    recovered.update(index for index in hits if index in gold)
                else:
                    wrong_passages += 1
        field_correct = filled and correct_passages > 0 and wrong_passages == 0 and unmatched_passages == 0
        outcomes[field] = {
            "gold_present": bool(gold),
            "gold_sentences": len(gold),
            "filled": filled,
            "field_correct": field_correct,
            "predicted_passages": correct_passages + wrong_passages + unmatched_passages,
            "correct_passages": correct_passages,
            "recovered_sentences": len(recovered),
        }
    return outcomes


def _ratio(numerator: int, denominator: int) -> float | None:
    if not denominator:
        return None
    return round(numerator / denominator, 4)


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or not precision + recall:
        return None
    return round(2 * precision * recall / (precision + recall), 4)


def _summarize(outcomes: list[dict[str, dict]]) -> dict:
    filled = correct = gold_fields = recovered_fields = gold_absent = abstained = 0
    gold_sentences = recovered_sentences = predicted = correct_passages = 0
    by_field = {
        field: {
            "filled": 0,
            "correct": 0,
            "gold_fields": 0,
            "recovered_fields": 0,
            "gold_sentences": 0,
            "recovered_sentences": 0,
            "predicted_passages": 0,
            "correct_passages": 0,
        }
        for field in SCORED_FIELDS
    }
    for paper in outcomes:
        for field in SCORED_FIELDS:
            item = paper[field]
            counts = by_field[field]
            predicted += item["predicted_passages"]
            correct_passages += item["correct_passages"]
            gold_sentences += item["gold_sentences"]
            recovered_sentences += item["recovered_sentences"]
            counts["gold_sentences"] += item["gold_sentences"]
            counts["recovered_sentences"] += item["recovered_sentences"]
            counts["predicted_passages"] += item["predicted_passages"]
            counts["correct_passages"] += item["correct_passages"]
            if item["filled"]:
                filled += 1
                counts["filled"] += 1
                if item["field_correct"]:
                    correct += 1
                    counts["correct"] += 1
            if item["gold_present"]:
                gold_fields += 1
                counts["gold_fields"] += 1
                if item["field_correct"]:
                    recovered_fields += 1
                    counts["recovered_fields"] += 1
            else:
                gold_absent += 1
                if not item["filled"]:
                    abstained += 1
    field_precision = _ratio(correct, filled)
    field_recall = _ratio(recovered_fields, gold_fields)
    sentence_precision = _ratio(correct_passages, predicted)
    sentence_recall = _ratio(recovered_sentences, gold_sentences)
    return {
        "papers": len(outcomes),
        "field_precision": field_precision,
        "field_recall": field_recall,
        "field_f1": _f1(field_precision, field_recall),
        "abstention_accuracy": _ratio(abstained, gold_absent),
        "accepted_fields": filled,
        "correct_fields": correct,
        "sentence_precision": sentence_precision,
        "sentence_recall": sentence_recall,
        "sentence_f1": _f1(sentence_precision, sentence_recall),
        "predicted_passages": predicted,
        "correct_passages": correct_passages,
        "gold_sentences": gold_sentences,
        "recovered_sentences": recovered_sentences,
        "fields": [
            {
                "field": field,
                "field_precision": _ratio(counts["correct"], counts["filled"]),
                "field_recall": _ratio(counts["recovered_fields"], counts["gold_fields"]),
                "sentence_precision": _ratio(counts["correct_passages"], counts["predicted_passages"]),
                "sentence_recall": _ratio(counts["recovered_sentences"], counts["gold_sentences"]),
                "gold_sentences": counts["gold_sentences"],
                "recovered_sentences": counts["recovered_sentences"],
            }
            for field, counts in by_field.items()
        ],
    }


def _group_predictions(predictions: list[dict]) -> dict[str, dict[str, dict[str, dict]]]:
    grouped: dict[str, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for row in predictions:
        if row.get("field") not in FIELD_LABELS:
            continue
        grouped[str(row["system"])][str(row["paper_id"])][str(row["field"])] = row
    return grouped


def score_public_roles(
    papers: list[RoleAbstract],
    predictions: list[dict],
    *,
    bootstrap_samples: int = 1000,
    seed: int = 0,
) -> dict:
    """Score every system that has a row for every test abstract."""
    by_system = _group_predictions(predictions)
    paper_ids = [paper.paper_id for paper in papers]
    report: dict[str, dict] = {}
    for system, per_paper in by_system.items():
        if any(paper_id not in per_paper for paper_id in paper_ids):
            continue
        outcomes = [paper_outcomes(paper, per_paper[paper.paper_id]) for paper in papers]
        by_dataset: dict[str, list[dict[str, dict]]] = defaultdict(list)
        for paper, outcome in zip(papers, outcomes, strict=True):
            by_dataset[paper.dataset].append(outcome)
        summary = _summarize(outcomes)
        summary["precision_ci"] = _bootstrap_field_precision(outcomes, bootstrap_samples, seed)
        summary["by_dataset"] = {
            dataset: _summarize(rows) for dataset, rows in sorted(by_dataset.items())
        }
        report[system] = summary
    return report


def _bootstrap_field_precision(outcomes: list[dict[str, dict]], samples: int, seed: int) -> dict:
    if not outcomes:
        return {"samples": 0, "low": None, "high": None}
    draw = random.Random(seed)
    values: list[float] = []
    size = len(outcomes)
    for _ in range(samples):
        chosen = [outcomes[draw.randrange(size)] for _ in range(size)]
        precision = _summarize(chosen)["field_precision"]
        if precision is not None:
            values.append(precision)
    if not values:
        return {"samples": 0, "low": None, "high": None}
    values.sort()
    low_index = max(0, int(0.025 * (len(values) - 1)))
    high_index = min(len(values) - 1, int(0.975 * (len(values) - 1)))
    return {"samples": len(values), "low": round(values[low_index], 4), "high": round(values[high_index], 4)}
