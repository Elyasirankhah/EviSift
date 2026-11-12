from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.dual_score import (  # noqa: E402
    complete_outcomes,
    gold_coverage_profile,
    judge_quotations,
    judgment_counts,
    role_outcomes,
)
from evisift.evaluation.public_roles import _summarize  # noqa: E402
from evisift.evaluation.reliability import paired_differences  # noqa: E402

REPORT = ROOT / "data" / "reports" / "evidence_dual_evaluation.json"
SEED = 0
BOOTSTRAP = 1000


def slim(outcomes: list[dict]) -> dict:
    summary = _summarize(outcomes)
    return {
        "field_precision": summary["field_precision"],
        "field_recall": summary["field_recall"],
        "field_f1": summary["field_f1"],
        "accepted_fields": summary["accepted_fields"],
        "correct_fields": summary["correct_fields"],
        "papers": summary["papers"],
    }


def main() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from evisift.evaluation.public_roles import parse_pubmed
    from scripts.eval_coda19 import checkpoints, locked_threshold
    from scripts.score_cleaned import load_coda, load_cs
    from scripts.train_role_baseline import RAW, VARIANTS, predict_probabilities

    if not torch.cuda.is_available():
        raise SystemExit("This comparison needs the cluster GPU. This process has no CUDA device.")
    cs = load_cs()
    pubmed = parse_pubmed((RAW / "pubmed200k" / "test.txt").read_text(encoding="utf-8"), "test")
    coda, _sentences, coda_stats = load_coda("test")
    keep = {paper.paper_id for paper in cs["test_clean"]}
    datasets = {
        "pubmed-200k-rct": pubmed,
        "csabstruct": cs["test"],
        "csabstruct-cleaned": cs["test_clean"],
        "coda-19": coda,
    }
    ready = checkpoints()
    if not ready:
        raise SystemExit("No frozen checkpoints were found.")
    spec = next(item for item in VARIANTS if item["name"] == "scibert-context")
    device = torch.device("cuda")
    stored = {name: {} for name in datasets}
    for item in ready:
        print(f"scoring {item['name']}", flush=True)
        threshold = locked_threshold(item["threshold_file"], item["kind"])
        tokenizer = AutoTokenizer.from_pretrained(item["checkpoint"])
        model = AutoModelForSequenceClassification.from_pretrained(item["checkpoint"]).to(device)
        cs_probabilities, _gold, _predicted = predict_probabilities(
            model, tokenizer, cs["test"], spec["contextual"], spec["max_length"], spec["batch_size"], device
        )
        clean_probabilities = [
            probs for paper, probs in zip(cs["test"], cs_probabilities, strict=True) if paper.paper_id in keep
        ]
        predicted = {
            "csabstruct": cs_probabilities,
            "csabstruct-cleaned": clean_probabilities,
            "pubmed-200k-rct": predict_probabilities(
                model, tokenizer, pubmed, spec["contextual"], spec["max_length"], spec["batch_size"], device
            )[0],
            "coda-19": predict_probabilities(
                model, tokenizer, coda, spec["contextual"], spec["max_length"], spec["batch_size"], device
            )[0],
        }
        del model
        torch.cuda.empty_cache()
        for name, papers in datasets.items():
            judgments = judge_quotations(papers, predicted[name], threshold)
            role = role_outcomes(judgments)
            complete = complete_outcomes(judgments)
            difference = paired_differences(role, complete, BOOTSTRAP, SEED)
            block = {
                "threshold": threshold,
                "role_match": slim(role),
                "complete_coverage": slim(complete),
                "role_minus_complete_f1": difference["difference"]["field_f1"],
                "role_minus_complete_f1_interval": difference["confidence_intervals"]["field_f1"],
                "judgments": judgment_counts(judgments),
            }
            stored[name][item["name"]] = block
            print(
                f"  {name}: role F1 {block['role_match']['field_f1']} "
                f"complete F1 {block['complete_coverage']['field_f1']} "
                f"difference {block['role_minus_complete_f1']} "
                f"({block['role_minus_complete_f1_interval']['low']} to "
                f"{block['role_minus_complete_f1_interval']['high']})",
                flush=True,
            )
            print(f"    {block['judgments']['statuses']}", flush=True)
    report = {
        "protocol": (
            "Role match means the quoted unit's existing gold label is the requested field. "
            "Complete coverage means every gold unit of that field was quoted. "
            "No new labels were created. wrong_field means the quotation's label is a different "
            "scored field. other_role means background, conclusions, or other. "
            "The difference is role-match field F1 minus complete-coverage field F1, "
            "with a paired abstract-level bootstrap of 1,000 resamples. "
            "Multi-unit fields are kept and scored partial when only some of their gold units are quoted."
        ),
        "gold_profile": {name: gold_coverage_profile(papers) for name, papers in datasets.items()},
        "coda_test_sentences": coda_stats,
        "models": stored,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
