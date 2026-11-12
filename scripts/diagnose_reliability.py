from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.coda19 import load_coda_zip  # noqa: E402
from evisift.evaluation.public_roles import parse_csabstruct, parse_pubmed  # noqa: E402
from evisift.evaluation.reliability import (  # noqa: E402
    COVERAGE_TARGETS,
    PRECISION_TARGETS,
    attach_intervals,
    collect_disagreements,
    find_duplicate_abstracts,
    outcomes_at_threshold,
    select_coverage,
    select_precision,
    sweep_thresholds,
    unit_profile,
)
from evisift.evaluation.role_baseline import THRESHOLDS  # noqa: E402

RAW = ROOT / "data" / "raw" / "public_roles"
REPORT = ROOT / "data" / "reports" / "reliability_diagnostic.json"
SAMPLE = ROOT / "data" / "reports" / "coda19_disagreement_sample.jsonl"
SEED = 0
BOOTSTRAP = 1000
PROTOCOL = (
    "Label inventories and sentence boundaries are counted on every available split. "
    "Duplicate abstracts are exact normalized-text matches. "
    "Locked thresholds are the development thresholds already stored for each frozen model. "
    f"Matched coverage uses fill rates {list(COVERAGE_TARGETS)} and matched precision uses {list(PRECISION_TARGETS)}. "
    "Those targets are round operating points, not values fit to CODA-19. "
    "The threshold that meets a target is read from that evaluation set after the locked score. "
    "It is a diagnostic of threshold confounding, not a new model selection. "
    "A wrong fill is a quoted unit whose gold label is not the requested field. "
    "definition_border means the gold label is adjacent in background, objective, methods, results, conclusions. "
    "scheme_gap means the gold label is other or conclusions. "
    "classification_error is any remaining gold label."
)


def load_groups() -> dict:
    groups: dict = {}
    pubmed_train = RAW / "pubmed200k" / "train.txt"
    if pubmed_train.exists() and pubmed_train.stat().st_size > 1_000_000:
        print("reading PubMed training abstracts", flush=True)
        groups["pubmed-200k-rct:train"] = parse_pubmed(pubmed_train.read_text(encoding="utf-8"), "train")
    else:
        print("PubMed training file is not on this machine", flush=True)
    for split in ("dev", "test"):
        path = RAW / "pubmed200k" / f"{split}.txt"
        groups[f"pubmed-200k-rct:{split}"] = parse_pubmed(path.read_text(encoding="utf-8"), split)
    for split in ("train", "dev", "test"):
        path = RAW / "csabstruct" / f"{split}.jsonl"
        groups[f"csabstruct:{split}"] = parse_csabstruct(path.read_text(encoding="utf-8"), split)
    archive = RAW / "coda19" / "CODA19_v1_20200504.zip"
    if not archive.exists():
        raise SystemExit(f"Missing CODA-19 zip: {archive}")
    for split in ("train", "dev", "test"):
        print(f"reading CODA-19 {split}", flush=True)
        groups[f"coda-19:{split}"] = load_coda_zip(archive, split)
    return groups


def compact(summary: dict, threshold: float, target: dict | None = None) -> dict:
    fields = []
    intervals = (summary.get("confidence_intervals") or {}).get("fields") or {}
    for row in summary["fields"]:
        fields.append(
            {
                "field": row["field"],
                "field_precision": row["field_precision"],
                "field_recall": row["field_recall"],
                "field_f1": _f1(row["field_precision"], row["field_recall"]),
                "confidence_intervals": intervals.get(row["field"]),
            }
        )
    payload = {
        "threshold": threshold,
        "coverage": summary["coverage"],
        "field_precision": summary["field_precision"],
        "field_recall": summary["field_recall"],
        "field_f1": summary["field_f1"],
        "accepted_fields": summary["accepted_fields"],
        "confidence_intervals": (summary.get("confidence_intervals") or {}).get("pooled"),
        "fields": fields,
    }
    if target:
        payload.update(target)
    return payload


def score_model(papers, probabilities, locked_threshold: float) -> dict:
    if not any(abs(locked_threshold - item) < 1e-6 for item in THRESHOLDS):
        raise RuntimeError(f"Locked threshold {locked_threshold} is outside the diagnostic grid")
    points = sweep_thresholds(papers, probabilities)
    locked = attach_intervals(outcomes_at_threshold(papers, probabilities, locked_threshold), BOOTSTRAP, SEED)
    coverage_rows = []
    for target in COVERAGE_TARGETS:
        chosen = select_coverage(points, target)
        scored = attach_intervals(
            outcomes_at_threshold(papers, probabilities, chosen["threshold"]), BOOTSTRAP, SEED
        )
        coverage_rows.append(
            compact(scored, chosen["threshold"], {"target_coverage": target, "coverage_gap": round(chosen["coverage"] - target, 4)})
        )
    precision_rows = []
    for target in PRECISION_TARGETS:
        choice = select_precision(points, target)
        if not choice["reached"]:
            closest = choice["closest"]
            precision_rows.append(
                {
                    "reached": False,
                    "target_precision": target,
                    "closest_threshold": None if closest is None else closest["threshold"],
                    "closest_precision": None if closest is None else closest["field_precision"],
                }
            )
            continue
        chosen = choice["point"]
        scored = attach_intervals(
            outcomes_at_threshold(papers, probabilities, chosen["threshold"]), BOOTSTRAP, SEED
        )
        precision_rows.append(compact(scored, chosen["threshold"], {"reached": True, "target_precision": target}))
    return {
        "locked": compact(locked, locked_threshold),
        "matched_coverage": coverage_rows,
        "matched_precision": precision_rows,
    }


def print_point(label: str, row: dict) -> None:
    if row.get("reached") is False:
        print(
            f"  {label}: precision {row['target_precision']} not reached "
            f"(closest {row['closest_precision']} at {row['closest_threshold']})",
            flush=True,
        )
        return
    interval = row.get("confidence_intervals") or {}
    precision = interval.get("field_precision") or {}
    recall = interval.get("field_recall") or {}
    print(
        f"  {label}: threshold {row['threshold']:.2f} coverage {row['coverage']} "
        f"P {row['field_precision']} ({precision.get('low')}-{precision.get('high')}) "
        f"R {row['field_recall']} ({recall.get('low')}-{recall.get('high')}) "
        f"F1 {row['field_f1']}",
        flush=True,
    )
    for field in row.get("fields") or []:
        print(
            f"    {field['field']}: P {field['field_precision']} R {field['field_recall']} F1 {field['field_f1']}",
            flush=True,
        )


def run_scores(test_groups: dict) -> tuple[dict, list[dict]]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scripts.eval_coda19 import checkpoints, locked_threshold
    from scripts.train_role_baseline import VARIANTS, predict_probabilities

    if not torch.cuda.is_available():
        raise SystemExit("Frozen-model scoring needs the cluster GPU. This process has no CUDA device.")
    ready = checkpoints()
    if not ready:
        raise SystemExit("No frozen checkpoints were found.")
    spec = next(item for item in VARIANTS if item["name"] == "scibert-context")
    device = torch.device("cuda")
    comparisons: dict[str, list[dict]] = {name: [] for name in test_groups}
    samples: list[dict] = []
    for item in ready:
        print(f"scoring {item['name']}", flush=True)
        threshold = locked_threshold(item["threshold_file"], item["kind"])
        tokenizer = AutoTokenizer.from_pretrained(item["checkpoint"])
        model = AutoModelForSequenceClassification.from_pretrained(item["checkpoint"]).to(device)
        for name, papers in test_groups.items():
            probabilities, _gold, _predicted = predict_probabilities(
                model,
                tokenizer,
                papers,
                spec["contextual"],
                spec["max_length"],
                spec["batch_size"],
                device,
            )
            block = score_model(papers, probabilities, threshold)
            block["model"] = item["name"]
            comparisons[name].append(block)
            print(name, item["name"], flush=True)
            print_point("locked", block["locked"])
            for row in block["matched_coverage"]:
                print_point(f"coverage {row['target_coverage']}", row)
            for row in block["matched_precision"]:
                print_point(f"precision {row.get('target_precision')}", row)
            if name == "coda-19:test":
                disagreements = collect_disagreements(papers, probabilities, threshold, seed=SEED)
                sample = disagreements.pop("sample")
                block["disagreements"] = disagreements
                print(
                    f"  CODA-19 wrong fills {disagreements['wrong_fills']} {disagreements['relation_counts']}",
                    flush=True,
                )
                for record in sample:
                    record["model"] = item["name"]
                    samples.append(record)
        del model
        torch.cuda.empty_cache()
    return comparisons, samples


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or not precision + recall:
        return None
    return round(2 * precision * recall / (precision + recall), 4)


def main() -> None:
    groups = load_groups()
    alignment = {}
    for name, papers in groups.items():
        profile = unit_profile(papers)
        alignment[name] = profile
        print(
            f"{name}: abstracts {profile['abstracts']} units {profile['units']} "
            f"median tokens {profile['tokens_per_unit_median']} "
            f"terminal {profile['share_terminal_punctuation']} "
            f"lowercase {profile['share_initial_lowercase']} "
            f"labels {profile['label_counts']}",
            flush=True,
        )
        for label, row in profile["cues"].items():
            total = row["units"] or 1
            print(
                f"  {label}: to-start {row['starts_with_to'] / total:.3f} own-work {row['own_work'] / total:.3f}",
                flush=True,
            )
    duplicates = find_duplicate_abstracts(groups)
    print("within-split duplicate texts", duplicates["within_group_duplicate_texts"], flush=True)
    print("cross-group duplicate texts", duplicates["cross_group_texts"], flush=True)
    report = {
        "protocol": PROTOCOL,
        "alignment": alignment,
        "duplicates": duplicates,
        "coverage_targets": list(COVERAGE_TARGETS),
        "precision_targets": list(PRECISION_TARGETS),
    }
    test_groups = {name: papers for name, papers in groups.items() if name.endswith(":test")}
    del groups
    if "--scores" in sys.argv:
        comparisons, samples = run_scores(test_groups)
        report["comparisons"] = comparisons
        SAMPLE.parent.mkdir(parents=True, exist_ok=True)
        with SAMPLE.open("w", encoding="utf-8") as handle:
            for record in samples:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"wrote {SAMPLE}", flush=True)
    else:
        print("Model comparison was not run. On the GPU node, rerun this script with --scores.", flush=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
