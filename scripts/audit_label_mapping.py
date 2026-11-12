from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.public_roles import parse_csabstruct, parse_pubmed  # noqa: E402
from evisift.evaluation.role_baseline import LABELS, canonical_label  # noqa: E402

RAW = ROOT / "data" / "raw" / "public_roles"
REPORT = ROOT / "data" / "reports" / "label_mapping_audit.json"
TO_START = re.compile(r"^to\b", re.IGNORECASE)
OWN_WORK = re.compile(r"\b(we|our|ours|this paper|this study)\b", re.IGNORECASE)


def profile(papers) -> dict:
    counts: Counter[str] = Counter()
    cues = {label: {"sentences": 0, "starts_with_to": 0, "own_work": 0} for label in LABELS}
    for paper in papers:
        for text, label in paper.sentences:
            name = canonical_label(label)
            counts[name] += 1
            row = cues[name]
            row["sentences"] += 1
            if TO_START.search(text.strip()):
                row["starts_with_to"] += 1
            if OWN_WORK.search(text):
                row["own_work"] += 1
    total = sum(counts.values())
    return {
        "abstracts": len(papers),
        "sentences": total,
        "label_counts": {label: counts[label] for label in LABELS if counts[label]},
        "cues": cues,
    }


def main() -> None:
    pubmed = parse_pubmed((RAW / "pubmed200k" / "dev.txt").read_text(encoding="utf-8"), "dev")
    cs = parse_csabstruct((RAW / "csabstruct" / "dev.jsonl").read_text(encoding="utf-8"), "dev")
    report = {
        "split": "development",
        "note": (
            "PubMed 200k RCT labels are structured-abstract section headings. "
            "CSAbstruct labels were assigned by crowd workers to free-form abstracts. "
            "CONCLUSIONS exists only in PubMed. OTHER exists only in CSAbstruct. "
            "Neither label is one of the three scored fields."
        ),
        "pubmed-200k-rct": profile(pubmed),
        "csabstruct": profile(cs),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, block in report.items():
        if not isinstance(block, dict) or "cues" not in block:
            continue
        print(name, block["label_counts"], flush=True)
        for label in ("objective", "methods", "results"):
            row = block["cues"][label]
            n = row["sentences"] or 1
            print(
                f"  {label}: to-start {row['starts_with_to'] / n:.3f} own-work {row['own_work'] / n:.3f}",
                flush=True,
            )
    print(f"wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
