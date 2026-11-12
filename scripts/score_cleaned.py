from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.coda19 import coda_sentence_groups, iter_coda_payloads, parse_coda_document  # noqa: E402
from evisift.evaluation.clean_splits import (  # noqa: E402
    fingerprints,
    harmonized_sentences,
    same_label_rejection_counts,
    without_overlap,
)
from evisift.evaluation.public_roles import RoleAbstract, parse_csabstruct  # noqa: E402
from evisift.evaluation.reliability import attach_intervals, outcomes_at_threshold  # noqa: E402
from evisift.evaluation.role_baseline import choose_threshold  # noqa: E402

RAW = ROOT / "data" / "raw" / "public_roles"
REPORT = ROOT / "data" / "reports" / "cleaned_evaluation.json"
SEED = 0
BOOTSTRAP = 1000


def load_cs() -> dict:
    train = parse_csabstruct((RAW / "csabstruct" / "train.jsonl").read_text(encoding="utf-8"), "train")
    dev = parse_csabstruct((RAW / "csabstruct" / "dev.jsonl").read_text(encoding="utf-8"), "dev")
    test = parse_csabstruct((RAW / "csabstruct" / "test.jsonl").read_text(encoding="utf-8"), "test")
    test_block = fingerprints(train) | fingerprints(dev)
    dev_block = fingerprints(test)
    return {
        "test": test,
        "test_clean": without_overlap(test, test_block),
        "dev_clean": without_overlap(dev, dev_block),
        "removed_from_test": len(test) - len(without_overlap(test, test_block)),
        "removed_from_dev": len(dev) - len(without_overlap(dev, dev_block)),
    }


def load_coda(split: str) -> tuple[list[RoleAbstract], list[RoleAbstract], dict]:
    archive = RAW / "coda19" / "CODA19_v1_20200504.zip"
    segments: list[RoleAbstract] = []
    sentences: list[RoleAbstract] = []
    mixed = groups = dropped = 0
    for payload in iter_coda_payloads(archive, split):
        paper = parse_coda_document(payload)
        if paper is not None:
            segments.append(paper)
        sentence_groups = coda_sentence_groups(payload)
        groups += len(sentence_groups)
        kept, n_mixed = harmonized_sentences(sentence_groups)
        mixed += n_mixed
        if not kept:
            dropped += 1
            continue
        sentences.append(
            RoleAbstract(
                paper_id=f"coda:{payload['paper_id']}",
                dataset="coda-19",
                split=split,
                sentences=kept,
            )
        )
    stats = {
        "split": split,
        "segment_abstracts": len(segments),
        "sentences": groups,
        "mixed_sentences_excluded": mixed,
        "abstracts_without_a_unanimous_sentence": dropped,
        "sentence_abstracts": len(sentences),
    }
    return segments, sentences, stats


def cell(papers, probabilities, threshold: float) -> dict:
    summary = attach_intervals(outcomes_at_threshold(papers, probabilities, threshold), BOOTSTRAP, SEED)
    summary["threshold"] = threshold
    return summary


def subset(papers, probabilities, keep: set[str]):
    chosen = [(paper, probs) for paper, probs in zip(papers, probabilities, strict=True) if paper.paper_id in keep]
    return [paper for paper, _probs in chosen], [probs for _paper, probs in chosen]


def print_cell(label: str, summary: dict) -> None:
    interval = (summary.get("confidence_intervals") or {}).get("pooled") or {}
    precision = interval.get("field_precision") or {}
    recall = interval.get("field_recall") or {}
    print(
        f"  {label}: threshold {summary['threshold']:.2f} "
        f"P {summary['field_precision']} ({precision.get('low')}-{precision.get('high')}) "
        f"R {summary['field_recall']} ({recall.get('low')}-{recall.get('high')}) "
        f"F1 {summary['field_f1']}",
        flush=True,
    )
    for row in summary["fields"]:
        f1 = None
        if row["field_precision"] is not None and row["field_recall"] is not None and row["field_precision"] + row["field_recall"]:
            f1 = round(2 * row["field_precision"] * row["field_recall"] / (row["field_precision"] + row["field_recall"]), 4)
        print(f"    {row['field']}: P {row['field_precision']} R {row['field_recall']} F1 {f1}", flush=True)


def slim(summary: dict) -> dict:
    return {
        "threshold": summary["threshold"],
        "field_precision": summary["field_precision"],
        "field_recall": summary["field_recall"],
        "field_f1": summary["field_f1"],
        "accepted_fields": summary["accepted_fields"],
        "papers": summary["papers"],
        "confidence_intervals": (summary.get("confidence_intervals") or {}).get("pooled"),
        "fields": summary["fields"],
    }


def main() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scripts.eval_coda19 import checkpoints, locked_threshold
    from scripts.train_role_baseline import VARIANTS, predict_probabilities

    if not torch.cuda.is_available():
        raise SystemExit("Frozen-model rescoring needs the cluster GPU. This process has no CUDA device.")
    cs = load_cs()
    print(
        f"CSAbstruct test {len(cs['test'])} removed {cs['removed_from_test']} "
        f"remaining {len(cs['test_clean'])} dev remaining {len(cs['dev_clean'])}",
        flush=True,
    )
    if len(cs["test_clean"]) == len(cs["test"]):
        raise SystemExit("No overlapping CSAbstruct test abstracts were found.")
    coda_test, sentence_test, test_stats = load_coda("test")
    coda_dev, sentence_dev, dev_stats = load_coda("dev")
    coda_train, sentence_train, _train_stats = load_coda("train")
    dev_block = fingerprints(coda_test) | fingerprints(coda_train)
    coda_dev_clean = without_overlap(coda_dev, dev_block)
    sentence_dev_clean = without_overlap(sentence_dev, fingerprints(sentence_test) | fingerprints(sentence_train))
    print(
        f"CODA-19 segments test {len(coda_test)} dev {len(coda_dev)} dev without test text {len(coda_dev_clean)}",
        flush=True,
    )
    print(
        f"CODA-19 unanimous sentences test abstracts {test_stats['sentence_abstracts']} "
        f"mixed sentences excluded {test_stats['mixed_sentences_excluded']}",
        flush=True,
    )
    ready = checkpoints()
    if not ready:
        raise SystemExit("No frozen checkpoints were found.")
    spec = next(item for item in VARIANTS if item["name"] == "scibert-context")
    device = torch.device("cuda")
    keep = {paper.paper_id for paper in cs["test_clean"]}
    models = []
    for item in ready:
        print(f"scoring {item['name']}", flush=True)
        locked = locked_threshold(item["threshold_file"], item["kind"])
        tokenizer = AutoTokenizer.from_pretrained(item["checkpoint"])
        model = AutoModelForSequenceClassification.from_pretrained(item["checkpoint"]).to(device)

        def predict(papers):
            probabilities, _gold, _predicted = predict_probabilities(
                model, tokenizer, papers, spec["contextual"], spec["max_length"], spec["batch_size"], device
            )
            return probabilities

        cs_probs = predict(cs["test"])
        cs_dev_probs = predict(cs["dev_clean"])
        coda_probs = predict(coda_test)
        coda_dev_probs = predict(coda_dev_clean)
        sentence_probs = predict(sentence_test)
        sentence_dev_probs = predict(sentence_dev_clean)
        del model
        torch.cuda.empty_cache()

        clean_papers, clean_probs = subset(cs["test"], cs_probs, keep)
        original = cell(cs["test"], cs_probs, locked)
        corrected = cell(clean_papers, clean_probs, locked)
        calibrated = choose_threshold(cs["dev_clean"], cs_dev_probs, "top1", item["name"])
        confirmatory = cell(clean_papers, clean_probs, float(calibrated["threshold"]))
        coda_locked = cell(coda_test, coda_probs, locked)
        coda_choice = choose_threshold(coda_dev_clean, coda_dev_probs, "top1", item["name"])
        coda_confirmatory = cell(coda_test, coda_probs, float(coda_choice["threshold"]))
        sentence_choice = choose_threshold(sentence_dev_clean, sentence_dev_probs, "top1", item["name"])
        sentence_confirmatory = cell(sentence_test, sentence_probs, float(sentence_choice["threshold"]))
        sentence_bridge = cell(sentence_test, sentence_probs, locked)
        rejections = same_label_rejection_counts(coda_test, coda_probs, locked)
        block = {
            "model": item["name"],
            "locked_threshold": locked,
            "csabstruct_original": slim(original),
            "csabstruct_corrected": slim(corrected),
            "csabstruct_confirmatory": slim(confirmatory),
            "coda_segments_locked": slim(coda_locked),
            "coda_segments_confirmatory": slim(coda_confirmatory),
            "coda_sentences_locked_bridge": slim(sentence_bridge),
            "coda_sentences_confirmatory": slim(sentence_confirmatory),
            "same_label_rejections": rejections,
        }
        models.append(block)
        print(item["name"], flush=True)
        print_cell("CS original locked", original)
        print_cell("CS corrected locked", corrected)
        print_cell("CS corrected dev-calibrated", confirmatory)
        print_cell("CODA segments locked", coda_locked)
        print_cell("CODA segments dev-calibrated", coda_confirmatory)
        print_cell("CODA sentences locked bridge", sentence_bridge)
        print_cell("CODA sentences dev-calibrated", sentence_confirmatory)
        print(f"  same-label rejections {rejections['rejections']} {rejections['reasons']}", flush=True)
    report = {
        "protocol": (
            "Primary scores use the original development thresholds. "
            "The corrected CSAbstruct score drops test abstracts whose text also appears in "
            "the CSAbstruct training or development file. "
            "Confirmatory thresholds are chosen on development abstracts that do not share "
            "text with the test split, then applied once. "
            "CODA-19 sentence scores join segments only when every segment in the sentence "
            "already has the same role. Mixed sentences are excluded and their labels are not changed. "
            "The locked-threshold sentence row is a bridge from the old threshold. "
            "The dev-calibrated sentence row is the confirmatory sentence score."
        ),
        "csabstruct": {
            "test_abstracts": len(cs["test"]),
            "removed": cs["removed_from_test"],
            "remaining": len(cs["test_clean"]),
            "calibration_abstracts": len(cs["dev_clean"]),
        },
        "coda_test": test_stats,
        "coda_dev": dev_stats,
        "coda_dev_without_test_text": len(coda_dev_clean),
        "models": models,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
