from __future__ import annotations

import math

import numpy as np

from evisift.evaluation.public_roles import SCORED_FIELDS

OUTCOME_KEYS = (
    "gold_present",
    "gold_sentences",
    "filled",
    "field_correct",
    "predicted_passages",
    "correct_passages",
    "recovered_sentences",
)


def pack_outcomes(outcomes: list[dict]) -> list[list[list[int]]]:
    return [[[int(paper[field][key]) for key in OUTCOME_KEYS] for field in SCORED_FIELDS] for paper in outcomes]


def unpack_outcomes(packed: list[list[list[int]]]) -> list[dict]:
    rows = []
    for paper in packed:
        row = {}
        for field, values in zip(SCORED_FIELDS, paper, strict=True):
            item = dict(zip(OUTCOME_KEYS, values, strict=True))
            for key in ("gold_present", "filled", "field_correct"):
                item[key] = bool(item[key])
            row[field] = item
        rows.append(row)
    return rows


def count_array(packed: list[list[list[int]]]) -> np.ndarray:
    """Per abstract and field: filled, correct, gold present, recovered."""
    raw = np.asarray(packed, dtype=np.int64)
    gold = raw[:, :, OUTCOME_KEYS.index("gold_present")]
    filled = raw[:, :, OUTCOME_KEYS.index("filled")]
    correct = raw[:, :, OUTCOME_KEYS.index("field_correct")] * filled
    recovered = correct * gold
    return np.stack([filled, correct, gold, recovered], axis=-1)


def f1_from_sums(sums: np.ndarray) -> float:
    filled, correct, gold, recovered = (float(value) for value in sums)
    if not filled or not gold:
        return math.nan
    precision = correct / filled
    recall = recovered / gold
    if not precision + recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def spread(values: list[float]) -> dict:
    clean = [value for value in values if value is not None and not math.isnan(value)]
    if not clean:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    array = np.asarray(clean, dtype=float)
    return {
        "n": len(clean),
        "mean": round(float(array.mean()), 4),
        "sd": round(float(array.std(ddof=1)), 4) if len(clean) > 1 else None,
        "min": round(float(array.min()), 4),
        "max": round(float(array.max()), 4),
    }


def _interval(values: list[float]) -> dict:
    clean = sorted(value for value in values if not math.isnan(value))
    if not clean:
        return {"low": None, "high": None}
    low = max(0, int(0.025 * (len(clean) - 1)))
    high = min(len(clean) - 1, int(0.975 * (len(clean) - 1)))
    return {"low": round(float(clean[low]), 4), "high": round(float(clean[high]), 4)}


def _mean_f1(runs: list[np.ndarray], weights: np.ndarray, picks: list[int]) -> tuple[float, list[float]]:
    pooled = []
    per_field = [[] for _ in SCORED_FIELDS]
    for pick in picks:
        sums = np.tensordot(weights, runs[pick], axes=1)
        pooled.append(f1_from_sums(sums.sum(axis=0)))
        for index in range(len(SCORED_FIELDS)):
            per_field[index].append(f1_from_sums(sums[index]))
    return float(np.mean(pooled)), [float(np.mean(values)) for values in per_field]


def paired_seed_bootstrap(
    left_runs: list[np.ndarray],
    right_runs: list[np.ndarray],
    samples: int,
    seed: int,
    resample_seeds: bool,
) -> dict:
    """Seed-mean F1 of left minus right on the same abstracts.

    Each resample draws abstracts with replacement and applies the same draw
    to every run. With resample_seeds, each side's seeds are also drawn with
    replacement, so the interval carries training-seed variation as well.
    """
    if not left_runs or not right_runs:
        raise ValueError("both sides need at least one run")
    size = left_runs[0].shape[0]
    if any(run.shape != left_runs[0].shape for run in left_runs + right_runs):
        raise ValueError("runs are not aligned on the same abstracts")
    ones = np.ones(size, dtype=np.int64)
    left_all = list(range(len(left_runs)))
    right_all = list(range(len(right_runs)))
    left_mean, left_fields = _mean_f1(left_runs, ones, left_all)
    right_mean, right_fields = _mean_f1(right_runs, ones, right_all)
    observed = left_mean - right_mean
    observed_fields = [a - b for a, b in zip(left_fields, right_fields, strict=True)]
    draw = np.random.default_rng(seed)
    pooled: list[float] = []
    fields: list[list[float]] = [[] for _ in SCORED_FIELDS]
    for _ in range(samples):
        weights = np.bincount(draw.integers(0, size, size), minlength=size)
        left_pick = list(draw.integers(0, len(left_runs), len(left_runs))) if resample_seeds else left_all
        right_pick = list(draw.integers(0, len(right_runs), len(right_runs))) if resample_seeds else right_all
        left_value, left_per_field = _mean_f1(left_runs, weights, left_pick)
        right_value, right_per_field = _mean_f1(right_runs, weights, right_pick)
        pooled.append(left_value - right_value)
        for index in range(len(SCORED_FIELDS)):
            fields[index].append(left_per_field[index] - right_per_field[index])
    return {
        "abstracts": int(size),
        "left_runs": len(left_runs),
        "right_runs": len(right_runs),
        "samples": samples,
        "resample_seeds": resample_seeds,
        "difference_f1": _round(observed),
        "interval_f1": _interval(pooled),
        "fields": {
            field: {"difference_f1": _round(observed_fields[index]), "interval_f1": _interval(fields[index])}
            for index, field in enumerate(SCORED_FIELDS)
        },
    }


def _round(value: float) -> float | None:
    number = float(value)
    if math.isnan(number):
        return None
    return round(number, 4)


def compare_corpora(left: list[dict], right: list[dict], samples: int, seed: int) -> dict:
    """CSAbstruct runs minus size-matched PubMed runs on one evaluation set.

    Each item has seed, field_f1, and counts with shape (abstracts, fields, 4).
    Seeds are paired when both corpora have that seed. The seed-mean interval
    resamples abstracts and seeds. Each per-seed interval resamples abstracts only.
    """
    right_by_seed = {int(item["seed"]): item for item in right}
    paired = [item for item in sorted(left, key=lambda item: int(item["seed"])) if int(item["seed"]) in right_by_seed]
    per_seed = {}
    higher = excludes = 0
    for item in paired:
        other = right_by_seed[int(item["seed"])]
        report = paired_seed_bootstrap([item["counts"]], [other["counts"]], samples, seed, False)
        per_seed[str(int(item["seed"]))] = report
        difference = report["difference_f1"]
        if difference is not None and difference > 0:
            higher += 1
        interval = report["interval_f1"]
        low, high = interval["low"], interval["high"]
        if low is not None and high is not None and (low > 0 or high < 0):
            excludes += 1
    seed_mean = None
    if paired:
        seed_mean = paired_seed_bootstrap(
            [item["counts"] for item in paired],
            [right_by_seed[int(item["seed"])]["counts"] for item in paired],
            samples,
            seed,
            True,
        )
    return {
        "spread_csabstruct": spread([item["field_f1"] for item in left]),
        "spread_pubmed_size_matched": spread([item["field_f1"] for item in right]),
        "paired_seeds": [int(item["seed"]) for item in paired],
        "seeds_cs_higher": higher,
        "seeds_interval_excludes_zero": excludes,
        "per_seed": per_seed,
        "seed_mean": seed_mean,
    }
