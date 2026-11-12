from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.coda19 import coda_sentence_groups, iter_coda_payloads  # noqa: E402
from evisift.evaluation.clean_splits import (  # noqa: E402
    fingerprints,
    gold_quote_census,
    harmonized_sentences,
    overlap_ids,
    without_overlap,
)
from evisift.evaluation.public_roles import parse_csabstruct, parse_pubmed  # noqa: E402

RAW = ROOT / "data" / "raw" / "public_roles"
REPORT = ROOT / "data" / "reports" / "metric_alignment_audit.json"


def main() -> None:
    cs_train = parse_csabstruct((RAW / "csabstruct" / "train.jsonl").read_text(encoding="utf-8"), "train")
    cs_dev = parse_csabstruct((RAW / "csabstruct" / "dev.jsonl").read_text(encoding="utf-8"), "dev")
    cs_test = parse_csabstruct((RAW / "csabstruct" / "test.jsonl").read_text(encoding="utf-8"), "test")
    blocked = fingerprints(cs_train) | fingerprints(cs_dev)
    leaked = overlap_ids(cs_test, blocked)
    cleaned = without_overlap(cs_test, blocked)
    pubmed_test = parse_pubmed((RAW / "pubmed200k" / "test.txt").read_text(encoding="utf-8"), "test")
    archive = RAW / "coda19" / "CODA19_v1_20200504.zip"
    coda_test = []
    from evisift.evaluation.coda19 import parse_coda_document

    mixed = sentences = 0
    for payload in iter_coda_payloads(archive, "test"):
        paper = parse_coda_document(payload)
        if paper is not None:
            coda_test.append(paper)
        groups = coda_sentence_groups(payload)
        sentences += len(groups)
        _kept, n_mixed = harmonized_sentences(groups)
        mixed += n_mixed
    report = {
        "csabstruct_test_abstracts": len(cs_test),
        "csabstruct_test_overlapping_train_or_dev": len(leaked),
        "csabstruct_test_remaining": len(cleaned),
        "field_rule_on_gold_quotes": {
            "csabstruct-test": gold_quote_census(cs_test),
            "pubmed-200k-rct-test": gold_quote_census(pubmed_test),
            "coda-19-test": gold_quote_census(coda_test),
        },
        "coda19_test_sentences": sentences,
        "coda19_test_mixed_sentences_excluded": mixed,
        "note": (
            "The field-rule census quotes each gold objective, methods, and results unit. "
            "It does not change gold labels. Mixed CODA-19 sentences are sentences whose "
            "segments do not all share one role; they are excluded from the harmonized set."
        ),
    }
    for name, block in report["field_rule_on_gold_quotes"].items():
        block.pop("examples", None)
        print(name, block["quotes"], block["reasons"], flush=True)
    print(
        f"CSAbstruct test {len(cs_test)} overlapping {len(leaked)} remaining {len(cleaned)}",
        flush=True,
    )
    print(f"CODA-19 test sentences {sentences} mixed excluded {mixed}", flush=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
