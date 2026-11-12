from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.identity_score import correctness_changes, outcomes_by_unit_id  # noqa: E402
from evisift.evaluation.public_roles import _summarize  # noqa: E402
from evisift.evaluation.reliability import outcomes_at_threshold, paired_differences  # noqa: E402

REPORT = ROOT / "data" / "reports" / "identity_scoring.json"
SEED = 0
BOOTSTRAP = 1000
PAIRS = (
    ("csabstruct-context-top1", "pubmed-context-top1"),
    ("csabstruct-context-top1", "mixed-context-top1"),
    ("mixed-context-top1", "pubmed-context-top1"),
    ("pubmed-context-top1", "pubmed-size-matched-context-top1"),
)


def score_both(papers, probabilities, threshold: float) -> dict:
    token = outcomes_at_threshold(papers, probabilities, threshold)
    identity = outcomes_by_unit_id(papers, probabilities, threshold)
    return {"token": token, "identity": identity}


def slim(outcomes: list[dict]) -> dict:
    summary = _summarize(outcomes)
    return {
        "field_precision": summary["field_precision"],
        "field_recall": summary["field_recall"],
        "field_f1": summary["field_f1"],
        "accepted_fields": summary["accepted_fields"],
        "papers": summary["papers"],
        "fields": [
            {
                "field": row["field"],
                "field_precision": row["field_precision"],
                "field_recall": row["field_recall"],
                "field_f1": _f1(row["field_precision"], row["field_recall"]),
            }
            for row in summary["fields"]
        ],
    }


def print_summary(label: str, summary: dict) -> None:
    print(
        f"  {label}: P {summary['field_precision']} R {summary['field_recall']} F1 {summary['field_f1']}",
        flush=True,
    )
    for row in summary["fields"]:
        print(f"    {row['field']}: P {row['field_precision']} R {row['field_recall']} F1 {row['field_f1']}", flush=True)


def print_pair(label: str, report: dict) -> None:
    interval = report["confidence_intervals"]["field_f1"]
    print(
        f"  {label}: F1 difference {report['difference']['field_f1']} "
        f"({interval['low']} to {interval['high']})",
        flush=True,
    )
    for field, block in report["fields"].items():
        field_interval = block["confidence_intervals"]
        print(
            f"    {field}: {block['difference']} ({field_interval['low']} to {field_interval['high']})",
            flush=True,
        )


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or not precision + recall:
        return None
    return round(2 * precision * recall / (precision + recall), 4)


def main() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scripts.eval_coda19 import checkpoints, locked_threshold
    from scripts.score_cleaned import load_coda, load_cs
    from scripts.train_role_baseline import RAW, VARIANTS, predict_probabilities
    from evisift.evaluation.public_roles import parse_pubmed

    if not torch.cuda.is_available():
        raise SystemExit("Identity scoring needs the cluster GPU. This process has no CUDA device.")
    cs = load_cs()
    pubmed = parse_pubmed((RAW / "pubmed200k" / "test.txt").read_text(encoding="utf-8"), "test")
    coda_segments, coda_sentences, coda_stats = load_coda("test")
    keep = {paper.paper_id for paper in cs["test_clean"]}
    ready = checkpoints()
    if not ready:
        raise SystemExit("No frozen checkpoints were found.")
    spec = next(item for item in VARIANTS if item["name"] == "scibert-context")
    device = torch.device("cuda")
    stored: dict[str, dict[str, dict]] = {}
    thresholds = {}
    for item in ready:
        print(f"scoring {item['name']}", flush=True)
        threshold = locked_threshold(item["threshold_file"], item["kind"])
        thresholds[item["name"]] = threshold
        tokenizer = AutoTokenizer.from_pretrained(item["checkpoint"])
        model = AutoModelForSequenceClassification.from_pretrained(item["checkpoint"]).to(device)

        def predict(papers):
            probabilities, _gold, _predicted = predict_probabilities(
                model, tokenizer, papers, spec["contextual"], spec["max_length"], spec["batch_size"], device
            )
            return probabilities

        cs_probabilities = predict(cs["test"])
        clean_papers = [paper for paper in cs["test"] if paper.paper_id in keep]
        clean_probabilities = [
            probs for paper, probs in zip(cs["test"], cs_probabilities, strict=True) if paper.paper_id in keep
        ]
        stored[item["name"]] = {
            "pubmed-200k-rct": score_both(pubmed, predict(pubmed), threshold),
            "csabstruct": score_both(cs["test"], cs_probabilities, threshold),
            "csabstruct-cleaned": score_both(clean_papers, clean_probabilities, threshold),
            "coda-19-segments": score_both(coda_segments, predict(coda_segments), threshold),
            "coda-19-unanimous-sentences": score_both(coda_sentences, predict(coda_sentences), threshold),
        }
        del model
        torch.cuda.empty_cache()

    evaluations = {}
    names = list(stored)
    for dataset in next(iter(stored.values())):
        print(dataset, flush=True)
        block = {"restricted_subset": dataset == "coda-19-unanimous-sentences", "models": {}, "differences": {}}
        if dataset == "coda-19-unanimous-sentences":
            block["excluded_mixed_sentences"] = coda_stats["mixed_sentences_excluded"]
        orders = {}
        for name in names:
            metrics = {}
            for metric in ("token", "identity"):
                summary = slim(stored[name][dataset][metric])
                metrics[metric] = summary
                print_summary(f"{name} {metric} threshold {thresholds[name]:.2f}", summary)
            metrics["decision_changes"] = correctness_changes(
                stored[name][dataset]["token"], stored[name][dataset]["identity"]
            )
            print(f"  decision changes {metrics['decision_changes']}", flush=True)
            block["models"][name] = metrics
        for metric in ("token", "identity"):
            orders[metric] = sorted(
                names,
                key=lambda name: (-(block["models"][name][metric]["field_f1"] or -1), name),
            )
        block["rank_order"] = orders
        block["rank_order_unchanged"] = orders["token"] == orders["identity"]
        print(f"  token order {orders['token']}", flush=True)
        print(f"  identity order {orders['identity']}", flush=True)
        print(f"  rank order unchanged {block['rank_order_unchanged']}", flush=True)
        available = set(names)
        for left_name, right_name in PAIRS:
            if left_name not in available or right_name not in available:
                continue
            for metric in ("token", "identity"):
                report = paired_differences(
                    stored[left_name][dataset][metric],
                    stored[right_name][dataset][metric],
                    BOOTSTRAP,
                    SEED,
                )
                key = f"{left_name} minus {right_name} {metric}"
                block["differences"][key] = report
                print_pair(key, report)
        evaluations[dataset] = block
    report = {
        "protocol": (
            "Token-overlap scores use the original field rule. Identity scores use the index of the "
            "quoted sentence or segment and its own gold label. Locked thresholds are unchanged. "
            "Differences are left model minus right model, with a paired abstract-level bootstrap of "
            "1,000 resamples. coda-19-unanimous-sentences drops sentences whose segments do not already "
            "share one role. That set is a restricted subset, and its gold labels are not rewritten."
        ),
        "coda_test_sentences": coda_stats,
        "evaluations": evaluations,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
