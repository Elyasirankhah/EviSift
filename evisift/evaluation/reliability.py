from __future__ import annotations

import hashlib
import random
import re
from collections import Counter

from evisift.evaluation.public_roles import (
    SCORED_FIELDS,
    RoleAbstract,
    _summarize,
    paper_outcomes,
)
from evisift.evaluation.role_baseline import (
    FIELD_CLASS,
    LABELS,
    THRESHOLDS,
    build_field_rows,
    canonical_label,
)
from evisift.textutil import normalize_ws

COVERAGE_TARGETS = (0.50, 0.75)
PRECISION_TARGETS = (0.70,)
ERROR_SAMPLE = 100
# Section order in a structured abstract. A quoted unit whose gold label is
# next to the requested field is a definition border. Other and conclusions
# are inventory gaps: conclusions exists only in PubMed, other only outside it.
BORDER = {
    "objective": frozenset({"background", "methods"}),
    "methods": frozenset({"objective", "results"}),
    "results": frozenset({"methods", "conclusions"}),
}
SCHEME_GAP = frozenset({"other", "conclusions"})
TO_START = re.compile(r"^to\b", re.IGNORECASE)
OWN_WORK = re.compile(r"\b(we|our|ours|this paper|this study)\b", re.IGNORECASE)


def unit_profile(papers: list[RoleAbstract]) -> dict:
    """Describe the annotation unit. PubMed and CSAbstruct units are sentences. CODA-19 units are clause segments."""
    lengths: list[int] = []
    terminal = initial_lower = 0
    counts: Counter[str] = Counter()
    cues = {label: {"units": 0, "starts_with_to": 0, "own_work": 0} for label in LABELS}
    for paper in papers:
        for text, label in paper.sentences:
            name = canonical_label(label)
            counts[name] += 1
            tokens = text.split()
            lengths.append(len(tokens))
            if text.rstrip().endswith((".", "!", "?")):
                terminal += 1
            if text[:1].islower():
                initial_lower += 1
            row = cues[name]
            row["units"] += 1
            if TO_START.search(text.strip()):
                row["starts_with_to"] += 1
            if OWN_WORK.search(text):
                row["own_work"] += 1
    total = len(lengths)
    lengths.sort()
    return {
        "abstracts": len(papers),
        "units": total,
        "tokens_per_unit_p10": _percentile_value(lengths, 0.10),
        "tokens_per_unit_median": _percentile_value(lengths, 0.50),
        "tokens_per_unit_p90": _percentile_value(lengths, 0.90),
        "share_terminal_punctuation": _ratio(terminal, total),
        "share_initial_lowercase": _ratio(initial_lower, total),
        "label_counts": {label: counts[label] for label in LABELS if counts[label]},
        "cues": {
            label: cues[label]
            for label in ("objective", "methods", "results")
            if cues[label]["units"]
        },
    }


def abstract_fingerprint(paper: RoleAbstract) -> str:
    text = normalize_ws(paper.text).lower()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_duplicate_abstracts(groups: dict[str, list[RoleAbstract]]) -> dict:
    """Exact abstract-text matches inside a split and across named groups."""
    index: dict[str, list[tuple[str, str]]] = {}
    for name, papers in groups.items():
        for paper in papers:
            index.setdefault(abstract_fingerprint(paper), []).append((name, paper.paper_id))
    within: Counter[str] = Counter()
    cross: Counter[str] = Counter()
    examples: list[dict] = []
    for hits in index.values():
        if len(hits) < 2:
            continue
        names = sorted({name for name, _paper_id in hits})
        if len(names) == 1:
            within[names[0]] += 1
            continue
        for left_index, left in enumerate(names):
            for right in names[left_index + 1 :]:
                cross[f"{left} | {right}"] += 1
        if len(examples) < 20:
            examples.append({"groups": names, "ids": hits[:8]})
    return {
        "within_group_duplicate_texts": dict(sorted(within.items())),
        "cross_group_texts": dict(sorted(cross.items())),
        "examples": examples,
    }


def outcomes_at_threshold(
    papers: list[RoleAbstract],
    probabilities: list[list[dict[str, float]]],
    threshold: float,
) -> list[dict]:
    rows = build_field_rows(papers, probabilities, threshold, "top1", "diagnostic")
    by_paper: dict[str, dict] = {}
    for row in rows:
        by_paper.setdefault(row["paper_id"], {})[row["field"]] = row
    return [paper_outcomes(paper, by_paper[paper.paper_id]) for paper in papers]


def coverage(summary: dict) -> float | None:
    slots = summary["papers"] * len(SCORED_FIELDS)
    return _ratio(summary["accepted_fields"], slots)


def sweep_thresholds(
    papers: list[RoleAbstract],
    probabilities: list[list[dict[str, float]]],
) -> list[dict]:
    points = []
    for threshold in THRESHOLDS:
        summary = _summarize(outcomes_at_threshold(papers, probabilities, threshold))
        summary["threshold"] = threshold
        summary["coverage"] = coverage(summary)
        points.append(summary)
    return points


def select_coverage(points: list[dict], target: float) -> dict:
    """Closest fill rate. A tie keeps the higher threshold."""
    if not points:
        raise ValueError("No threshold points to match")
    return min(points, key=lambda point: (abs(point["coverage"] - target), -point["threshold"]))


def select_precision(points: list[dict], target: float) -> dict:
    """Highest recall among thresholds whose precision reaches the target. A tie keeps the higher threshold."""
    eligible = [
        point
        for point in points
        if point.get("field_precision") is not None and point["field_precision"] + 1e-9 >= target
    ]
    if not eligible:
        finite = [point for point in points if point.get("field_precision") is not None]
        closest = max(finite, key=lambda point: (point["field_precision"], point["threshold"])) if finite else None
        return {"reached": False, "target_precision": target, "closest": closest}
    chosen = max(eligible, key=lambda point: (point["field_recall"] or -1.0, point["threshold"]))
    return {"reached": True, "target_precision": target, "point": chosen}


def attach_intervals(outcomes: list[dict], samples: int, seed: int) -> dict:
    summary = _summarize(outcomes)
    summary["coverage"] = coverage(summary)
    summary["confidence_intervals"] = _bootstrap(outcomes, samples, seed) if samples else None
    return summary


def disagreement_record(paper: RoleAbstract, field: str, passage: str) -> dict:
    """One wrong exact quote. Boundary flags are separate from the label relation."""
    matches = [(text, canonical_label(label)) for text, label in paper.sentences if text == passage]
    if not matches:
        relation = "unaligned"
        gold_label = None
        text = passage
    else:
        text, gold_label = matches[0]
        relation = _relation(field, gold_label)
        if len({label for _text, label in matches}) > 1:
            relation = "ambiguous_duplicate_sentence"
    stripped = text.rstrip()
    requested = FIELD_CLASS[field]
    gold_units = [
        {"text": sentence, "label": canonical_label(label)}
        for sentence, label in paper.sentences
        if canonical_label(label) == requested
    ]
    return {
        "paper_id": paper.paper_id,
        "field": field,
        "quoted": text,
        "quoted_gold_label": gold_label,
        "relation": relation,
        "terminal_punctuation": stripped.endswith((".", "!", "?")),
        "starts_lowercase": bool(stripped[:1].islower()),
        "tokens": len(stripped.split()),
        "gold_units": gold_units,
    }


def collect_disagreements(
    papers: list[RoleAbstract],
    probabilities: list[list[dict[str, float]]],
    threshold: float,
    sample_size: int = ERROR_SAMPLE,
    seed: int = 0,
) -> dict:
    """Wrong filled fields only. Abstentions are silence, not a label disagreement."""
    rows = build_field_rows(papers, probabilities, threshold, "top1", "diagnostic")
    by_paper: dict[str, dict] = {}
    for row in rows:
        by_paper.setdefault(row["paper_id"], {})[row["field"]] = row
    records = []
    for paper in papers:
        outcomes = paper_outcomes(paper, by_paper[paper.paper_id])
        for field in SCORED_FIELDS:
            item = outcomes[field]
            row = by_paper[paper.paper_id][field]
            if item["filled"] and not item["field_correct"]:
                passage = row["passages"][0]
                records.append(disagreement_record(paper, field, passage))
    relation_counts = Counter(record["relation"] for record in records)
    fragment_counts = Counter(record["relation"] for record in records if not record["terminal_punctuation"])
    sentence_counts = Counter(record["relation"] for record in records if record["terminal_punctuation"])
    confusion = Counter(
        f"{record['field']} quoted {record['quoted_gold_label']}" for record in records
    )
    draw = random.Random(seed)
    order = list(range(len(records)))
    draw.shuffle(order)
    sample = [records[index] for index in order[:sample_size]]
    return {
        "wrong_fills": len(records),
        "relation_counts": dict(sorted(relation_counts.items())),
        "relation_counts_without_terminal_punctuation": dict(sorted(fragment_counts.items())),
        "relation_counts_with_terminal_punctuation": dict(sorted(sentence_counts.items())),
        "confusion": dict(sorted(confusion.items())),
        "sample": sample,
    }


def _relation(field: str, gold_label: str) -> str:
    requested = FIELD_CLASS[field]
    if gold_label == requested:
        return "wrong_span_same_label"
    if gold_label in BORDER[requested]:
        return "definition_border"
    if gold_label in SCHEME_GAP:
        return "scheme_gap"
    return "classification_error"


def _bootstrap(outcomes: list[dict], samples: int, seed: int) -> dict:
    if not outcomes or samples < 1:
        return {}
    draw = random.Random(seed)
    size = len(outcomes)
    pooled = {"field_precision": [], "field_recall": [], "field_f1": []}
    per_field = {
        field: {"field_precision": [], "field_recall": [], "field_f1": []} for field in SCORED_FIELDS
    }
    for _ in range(samples):
        chosen = [outcomes[draw.randrange(size)] for _ in range(size)]
        summary = _summarize(chosen)
        for name in pooled:
            if summary[name] is not None:
                pooled[name].append(summary[name])
        for row in summary["fields"]:
            bucket = per_field[row["field"]]
            for name in ("field_precision", "field_recall"):
                if row[name] is not None:
                    bucket[name].append(row[name])
            f1 = _f1(row["field_precision"], row["field_recall"])
            if f1 is not None:
                bucket["field_f1"].append(f1)
    return {
        "samples": samples,
        "pooled": {name: _interval(values) for name, values in pooled.items()},
        "fields": {
            field: {name: _interval(values) for name, values in bucket.items()} for field, bucket in per_field.items()
        },
    }


def _interval(values: list[float]) -> dict:
    if not values:
        return {"low": None, "high": None}
    ordered = sorted(values)
    low_index = max(0, int(0.025 * (len(ordered) - 1)))
    high_index = min(len(ordered) - 1, int(0.975 * (len(ordered) - 1)))
    return {"low": round(ordered[low_index], 4), "high": round(ordered[high_index], 4)}


def paired_differences(left: list[dict], right: list[dict], samples: int, seed: int) -> dict:
    """Abstract-level bootstrap of left minus right. Both models use the same drawn abstracts."""
    if len(left) != len(right):
        raise ValueError("Paired comparison received different numbers of abstracts")
    observed = _difference(_summarize(left), _summarize(right))
    if not left or samples < 1:
        return {"abstracts": len(left), "difference": observed, "confidence_intervals": None, "fields": {}}
    draw = random.Random(seed)
    size = len(left)
    pooled = {"field_precision": [], "field_recall": [], "field_f1": []}
    per_field = {field: [] for field in SCORED_FIELDS}
    for _ in range(samples):
        indexes = [draw.randrange(size) for _ in range(size)]
        sample = _difference(
            _summarize([left[index] for index in indexes]),
            _summarize([right[index] for index in indexes]),
        )
        for name in pooled:
            if sample[name] is not None:
                pooled[name].append(sample[name])
        for field, value in sample["fields"].items():
            if value is not None:
                per_field[field].append(value)
    return {
        "abstracts": size,
        "samples": samples,
        "difference": observed,
        "confidence_intervals": {name: _interval(values) for name, values in pooled.items()},
        "fields": {
            field: {"difference": observed["fields"][field], "confidence_intervals": _interval(values)}
            for field, values in per_field.items()
        },
    }


def _difference(left: dict, right: dict) -> dict:
    left_fields = {row["field"]: row for row in left["fields"]}
    right_fields = {row["field"]: row for row in right["fields"]}
    fields = {}
    for field in SCORED_FIELDS:
        left_f1 = _f1(left_fields[field]["field_precision"], left_fields[field]["field_recall"])
        right_f1 = _f1(right_fields[field]["field_precision"], right_fields[field]["field_recall"])
        fields[field] = _subtract(left_f1, right_f1)
    return {
        "field_precision": _subtract(left["field_precision"], right["field_precision"]),
        "field_recall": _subtract(left["field_recall"], right["field_recall"]),
        "field_f1": _subtract(left["field_f1"], right["field_f1"]),
        "fields": fields,
    }


def _subtract(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return round(left - right, 4)


def _percentile_value(ordered: list[int], quantile: float) -> int | None:
    if not ordered:
        return None
    index = min(len(ordered) - 1, max(0, int(quantile * (len(ordered) - 1))))
    return ordered[index]


def _ratio(numerator: int, denominator: int) -> float | None:
    if not denominator:
        return None
    return round(numerator / denominator, 4)


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or not precision + recall:
        return None
    return round(2 * precision * recall / (precision + recall), 4)
