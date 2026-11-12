from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.public_roles import parse_pubmed, score_public_roles  # noqa: E402
from evisift.evaluation.role_baseline import LABELS, canonical_label, classification_report  # noqa: E402
from evisift.evaluation.unit_labels import (  # noqa: E402
    SYSTEM,
    abstain_field_rows,
    field_rows_from_labels,
    parse_unit_labels,
    user_prompt,
)
from evisift.extraction.qwen_extractor import VLLMClient  # noqa: E402
from scripts.score_cleaned import load_coda, load_cs  # noqa: E402
from scripts.train_role_baseline import RAW, write_json  # noqa: E402

PREDICTIONS = ROOT / "data" / "reports" / "llm_sentence_labels.jsonl"
REPORT = ROOT / "data" / "reports" / "llm_sentence_labels.json"
SETS = ("pubmed-200k-rct", "csabstruct", "coda-19-segments")


def load_sets(names: list[str]) -> dict:
    loaded = {}
    if "pubmed-200k-rct" in names:
        loaded["pubmed-200k-rct"] = parse_pubmed(
            (RAW / "pubmed200k" / "test.txt").read_text(encoding="utf-8"), "test"
        )
    if "csabstruct" in names:
        loaded["csabstruct"] = load_cs()["test"]
    if "coda-19-segments" in names:
        segments, _sentences, stats = load_coda("test")
        loaded["coda-19-segments"] = segments
        print(f"coda-19 segments {len(segments)} mixed sentences excluded {stats['mixed_sentences_excluded']}", flush=True)
    return loaded


def _done(system: str) -> set[str]:
    if not PREDICTIONS.exists():
        return set()
    finished = set()
    for line in PREDICTIONS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("model") == system:
            finished.add(row["paper_id"])
    return finished


def _append(row: dict) -> None:
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def label_sets(sets: dict, base_url: str, model: str, system: str) -> None:
    if "api.openai.com" in base_url:
        raise SystemExit("This script uses the local model server. It does not call the paid OpenAI API.")
    client = VLLMClient(base_url=base_url, model=model, max_tokens=800)
    failures = 0
    for name, papers in sets.items():
        finished = _done(system)
        pending = [paper for paper in papers if paper.paper_id not in finished]
        print(f"{name}: {len(papers) - len(pending)} saved, {len(pending)} left", flush=True)
        for index, paper in enumerate(pending, start=1):
            units = [text for text, _label in paper.sentences]
            try:
                raw = client.complete(SYSTEM, user_prompt(units))
            except RuntimeError as exc:
                failures += 1
                print(f"  server error {failures}: {exc}", flush=True)
                if failures >= 5:
                    raise SystemExit("The model server failed five times in a row. Restart it and run this command again.")
                continue
            failures = 0
            try:
                labels = parse_unit_labels(raw, len(units))
                row = {"ok": True, "labels": labels, "error": None}
            except (ValueError, json.JSONDecodeError) as exc:
                row = {"ok": False, "labels": None, "error": str(exc)[:200]}
            _append(
                {
                    "model": system,
                    "endpoint_model": model,
                    "eval_set": name,
                    "paper_id": paper.paper_id,
                    "dataset": paper.dataset,
                    **row,
                }
            )
            if index % 25 == 0 or index == len(pending):
                print(f"  {name} {index} / {len(pending)}", flush=True)


def _latest(system: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not PREDICTIONS.exists():
        return rows
    for line in PREDICTIONS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("model") == system:
            rows[row["paper_id"]] = row
    return rows


def score_saved(sets: dict, system: str, endpoint_model: str) -> dict:
    saved = _latest(system)
    evaluations = {}
    f1_values = []
    complete = True
    for name, papers in sets.items():
        present = [paper for paper in papers if paper.paper_id in saved]
        complete = complete and len(present) == len(papers)
        field_rows = []
        gold: list[str] = []
        predicted: list[str] = []
        parsed = failed = 0
        for paper in present:
            row = saved[paper.paper_id]
            labels = row.get("labels")
            try:
                if not row.get("ok") or not isinstance(labels, list):
                    raise ValueError("unparsed")
                field_rows.extend(field_rows_from_labels(paper, labels, system))
                gold.extend(canonical_label(label) for _text, label in paper.sentences)
                predicted.extend(labels)
                parsed += 1
            except (ValueError, TypeError):
                field_rows.extend(abstain_field_rows(paper, system))
                failed += 1
        summary = (
            score_public_roles(present, field_rows, bootstrap_samples=1000, seed=0).get(system)
            if present
            else None
        )
        sentence = classification_report(gold, predicted, list(LABELS)) if gold else None
        cell = {
            "papers_total": len(papers),
            "papers_scored": len(present),
            "parsed": parsed,
            "parse_failures": failed,
            "field_precision": None if summary is None else summary["field_precision"],
            "field_recall": None if summary is None else summary["field_recall"],
            "field_f1": None if summary is None else summary["field_f1"],
            "precision_ci": None if summary is None else summary["precision_ci"],
            "sentence_macro_f1": None if sentence is None else sentence["macro_f1"],
            "sentence_accuracy": None if sentence is None else sentence["accuracy"],
        }
        if cell["field_f1"] is not None and len(present) == len(papers):
            f1_values.append(cell["field_f1"])
        evaluations[name] = cell
        print(
            f"{name}: parsed {parsed} failed {failed} "
            f"P {cell['field_precision']} R {cell['field_recall']} F1 {cell['field_f1']} "
            f"sentence macro F1 {cell['sentence_macro_f1']}",
            flush=True,
        )
    span = None
    if complete and len(f1_values) >= 2:
        span = round(max(f1_values) - min(f1_values), 4)
    return {
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "protocol": (
            "Zero-shot labeling of the given units. The field quote is the first unit "
            "labeled with that role. No labeled unit means abstention. Unusable JSON abstains "
            "and is excluded from the sentence score. complete is true only when every abstract "
            "in the requested sets has a saved response. The cross-set field-F1 span is omitted "
            "until then."
        ),
        "system": system,
        "endpoint_model": endpoint_model,
        "complete": complete,
        "cross_set_field_f1_span": span,
        "evaluations": evaluations,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--system-name", required=True)
    parser.add_argument("--sets", default=",".join(SETS))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    names = [part.strip() for part in args.sets.split(",") if part.strip()]
    unknown = [name for name in names if name not in SETS]
    if unknown or not names:
        raise SystemExit(f"Unknown set. Choices: {', '.join(SETS)}")
    requested = load_sets(names)
    if not args.score_only:
        label_sets(requested, args.base_url, args.model, args.system_name)
    report_sets = requested if names == list(SETS) else load_sets(list(SETS))
    report_path = REPORT
    existing = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {"models": {}}
    existing.setdefault("models", {})[args.system_name] = score_saved(report_sets, args.system_name, args.model)
    write_json(report_path, existing)
    print(f"wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
