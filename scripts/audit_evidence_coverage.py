from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.coda19 import load_coda_zip  # noqa: E402
from evisift.evaluation.dual_score import gold_coverage_profile  # noqa: E402
from evisift.evaluation.public_roles import parse_csabstruct, parse_pubmed  # noqa: E402

RAW = ROOT / "data" / "raw" / "public_roles"
REPORT = ROOT / "data" / "reports" / "evidence_coverage_profile.json"


def main() -> None:
    groups = {
        "pubmed-200k-rct": parse_pubmed((RAW / "pubmed200k" / "test.txt").read_text(encoding="utf-8"), "test"),
        "csabstruct": parse_csabstruct((RAW / "csabstruct" / "test.jsonl").read_text(encoding="utf-8"), "test"),
        "coda-19": load_coda_zip(RAW / "coda19" / "CODA19_v1_20200504.zip", "test"),
    }
    report = {}
    for name, papers in groups.items():
        profile = gold_coverage_profile(papers)
        report[name] = profile
        print(name, flush=True)
        for field, block in profile["fields"].items():
            print(
                f"  {field}: gold fields {block['gold_fields']} "
                f"single {block['share_single_unit']} multi {block['multi_unit_fields']}",
                flush=True,
            )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
