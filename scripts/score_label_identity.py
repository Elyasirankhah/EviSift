from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.public_roles import (  # noqa: E402
    FIELD_LABELS,
    _summarize,
    parse_csabstruct,
    parse_pubmed,
    score_public_roles,
)
from evisift.evaluation.unit_labels import abstain_field_rows, field_rows_from_labels  # noqa: E402
from scripts.score_cleaned import load_coda  # noqa: E402

RAW = ROOT / "data" / "raw" / "public_roles"
PREDICTIONS = ROOT / "data" / "reports" / "llm_sentence_labels.jsonl"
SETS = ("pubmed-200k-rct", "csabstruct", "coda-19-segments")


def load_sets() -> dict:
    coda, _sentences, stats = load_coda("test")
    print(
        f"coda segments {len(coda)} mixed sentences excluded {stats['mixed_sentences_excluded']}",
        flush=True,
    )
    return {
        "pubmed-200k-rct": parse_pubmed((RAW / "pubmed200k" / "test.txt").read_text(encoding="utf-8"), "test"),
        "csabstruct": parse_csabstruct((RAW / "csabstruct" / "test.jsonl").read_text(encoding="utf-8"), "test"),
        "coda-19-segments": coda,
    }


def latest(system: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in PREDICTIONS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("model") == system:
            rows[row["paper_id"]] = row
    return rows


def identity_outcome(paper, fields: dict[str, dict]) -> dict:
    outcome = {}
    for field, allowed in FIELD_LABELS.items():
        gold = [index for index, (_text, label) in enumerate(paper.sentences) if label in allowed]
        indexes = list(fields[field].get("unit_indexes") or [])
        labels = [paper.sentences[index][1] for index in indexes]
        correct = sum(label in allowed for label in labels)
        wrong = len(labels) - correct
        filled = bool(indexes)
        outcome[field] = {
            "gold_present": bool(gold),
            "gold_sentences": len(gold),
            "filled": filled,
            "field_correct": filled and correct > 0 and wrong == 0,
            "predicted_passages": len(indexes),
            "correct_passages": correct,
            "recovered_sentences": len({index for index in indexes if index in set(gold)}),
        }
    return outcome


def score_system(sets: dict, system: str) -> None:
    saved = latest(system)
    print(f"\n{system} saved {len(saved)}", flush=True)
    for name in SETS:
        papers = sets[name]
        present = [paper for paper in papers if paper.paper_id in saved]
        missing = len(papers) - len(present)
        field_rows = []
        identity = []
        failed = 0
        for paper in present:
            row = saved[paper.paper_id]
            labels = row.get("labels")
            try:
                if not row.get("ok") or not isinstance(labels, list):
                    raise ValueError("unparsed")
                rows = field_rows_from_labels(paper, labels, system)
            except (ValueError, TypeError):
                rows = abstain_field_rows(paper, system)
                failed += 1
            field_rows.extend(rows)
            identity.append(identity_outcome(paper, {item["field"]: item for item in rows}))
        token = score_public_roles(present, field_rows, bootstrap_samples=0).get(system)
        index = _summarize(identity)
        print(
            f"  {name}: papers {len(papers)} scored {len(present)} missing {missing} failed {failed}",
            flush=True,
        )
        print(
            f"    token  P {token['field_precision']} R {token['field_recall']} F1 {token['field_f1']}",
            flush=True,
        )
        print(
            f"    index  P {index['field_precision']} R {index['field_recall']} F1 {index['field_f1']}",
            flush=True,
        )
        for row in index["fields"]:
            print(
                f"      {row['field']}: P {row['field_precision']} R {row['field_recall']}",
                flush=True,
            )


def main() -> None:
    sets = load_sets()
    for name, papers in sets.items():
        print(f"{name} abstracts {len(papers)}", flush=True)
    for system in ("qwen2.5-14b-labels", "llama3.1-8b-labels"):
        score_system(sets, system)


if __name__ == "__main__":
    main()
