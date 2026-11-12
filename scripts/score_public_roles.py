from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.public_roles import (  # noqa: E402
    SCORED_FIELDS,
    file_sha256,
    parse_csabstruct,
    parse_pubmed,
    score_public_roles,
)
from evisift.extraction.heuristic_extractor import HeuristicExtractor  # noqa: E402
from evisift.extraction.qwen_extractor import QwenExtractor, VLLMClient  # noqa: E402
from evisift.extraction.semantic_role import apply_semantic_roles  # noqa: E402
from evisift.extraction.verify_evidence import verify_record  # noqa: E402
from evisift.schema import ANALYSIS_FIELDS, PaperAnalysisRecord, SourceDocument  # noqa: E402

RAW = ROOT / "data" / "raw" / "public_roles"
MANIFEST = ROOT / "data" / "gold" / "public_role_manifest.json"
PREDICTIONS = ROOT / "data" / "reports" / "public_role_predictions.jsonl"
REPORT = ROOT / "data" / "reports" / "public_role_evaluation.json"
SOURCES = (
    ("pubmed-200k-rct", "dev", RAW / "pubmed200k" / "dev.txt", "pubmed"),
    ("pubmed-200k-rct", "test", RAW / "pubmed200k" / "test.txt", "pubmed"),
    ("csabstruct", "dev", RAW / "csabstruct" / "dev.jsonl", "csabstruct"),
    ("csabstruct", "test", RAW / "csabstruct" / "test.jsonl", "csabstruct"),
    ("csabstruct", "train", RAW / "csabstruct" / "train.jsonl", "csabstruct"),
)


def _load_split(dataset: str, split: str, path: Path, kind: str):
    text = path.read_text(encoding="utf-8")
    if kind == "pubmed":
        return parse_pubmed(text, split)
    return parse_csabstruct(text, split)


def _manifest_sources() -> list[dict]:
    sources = []
    for dataset, split, path, kind in SOURCES:
        if not path.exists():
            raise SystemExit(f"Missing dataset file: {path}")
        papers = _load_split(dataset, split, path, kind)
        sources.append(
            {
                "dataset": dataset,
                "split": split,
                "sha256": file_sha256(str(path)),
                "papers": len(papers),
                "sentences": sum(len(paper.sentences) for paper in papers),
                "scored": split == "test",
            }
        )
    return sources


def ensure_manifest() -> dict:
    sources = _manifest_sources()
    if MANIFEST.exists():
        current = json.loads(MANIFEST.read_text(encoding="utf-8"))
        stored = {(item["dataset"], item["split"]): item["sha256"] for item in current["sources"]}
        for item in sources:
            previous = stored.get((item["dataset"], item["split"]))
            if previous and previous != item["sha256"]:
                raise SystemExit(f"Frozen {item['dataset']} {item['split']} file changed.")
        return current
    manifest = {
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "scored_fields": list(SCORED_FIELDS),
        "unscored_fields": ["data", "limitations"],
        "note": (
            "Official author splits. The test abstracts are the evaluation. "
            "Development and training files are checksummed and are not scored."
        ),
        "sources": sources,
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _document(paper) -> SourceDocument:
    return SourceDocument(
        paper_id=paper.paper_id,
        title="",
        text=paper.text,
        source_kind="abstract",
        sections={"abstract": paper.text},
    )


def _rows(system: str, paper, record: PaperAnalysisRecord, audits: list) -> list[dict]:
    by_field = {audit.field_name: audit for audit in audits}
    written = []
    for field in ANALYSIS_FIELDS:
        value = getattr(record, field)
        passages = [span.passage for span in value.evidence if span.passage]
        audit = by_field[field]
        written.append(
            {
                "system": system,
                "paper_id": paper.paper_id,
                "dataset": paper.dataset,
                "field": field,
                "status": value.status if value.text else "unknown",
                "text": value.text,
                "passages": passages,
                "decision": audit.decision,
                "reason": audit.reason,
            }
        )
    return written


def _read_predictions() -> list[dict]:
    if not PREDICTIONS.exists():
        return []
    raw = PREDICTIONS.read_text(encoding="utf-8")
    lines = raw.splitlines()
    rows: list[dict] = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
            PREDICTIONS.write_text("\n".join(lines[:index]) + ("\n" if index else ""), encoding="utf-8")
            break
    return rows


def _append_predictions(rows: list[dict]) -> None:
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _done(rows: list[dict], system: str) -> set[str]:
    counts: dict[str, int] = {}
    for row in rows:
        if row.get("system") != system:
            continue
        counts[row["paper_id"]] = counts.get(row["paper_id"], 0) + 1
    return {paper_id for paper_id, count in counts.items() if count >= len(ANALYSIS_FIELDS)}


def run_keyword(papers: list) -> None:
    existing = _read_predictions()
    done = _done(existing, "keyword") & _done(existing, "keyword-role")
    pending = [paper for paper in papers if paper.paper_id not in done]
    if not pending:
        print(f"keyword already saved for {len(done)} abstracts", flush=True)
        return
    extractor = HeuristicExtractor()
    stamped = datetime.now(timezone.utc).isoformat()
    for paper in pending:
        document = _document(paper)
        verified, audits = verify_record(extractor.extract(document, stamped), document.text)
        gated, role_audits = apply_semantic_roles(verified)
        _append_predictions(_rows("keyword", paper, verified, audits) + _rows("keyword-role", paper, gated, role_audits))
    print(f"keyword saved {len(pending)} abstracts", flush=True)


def _empty(paper_id: str, stamped: str, extractor: str) -> PaperAnalysisRecord:
    return PaperAnalysisRecord(
        paper_id=paper_id,
        extractor=extractor,
        source_kind="abstract",
        extracted_at=stamped,
    )


def run_endpoint(papers: list, workers: int, base_url: str, model: str, system_name: str) -> int:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    verbatim_name = f"{system_name}-verbatim"
    role_name = f"{system_name}-role"
    existing = _read_predictions()
    done = _done(existing, verbatim_name) & _done(existing, role_name)
    pending = [paper for paper in papers if paper.paper_id not in done]
    finished = len(papers) - len(pending)
    print(f"resume {finished} saved, {len(pending)} left", flush=True)
    if not pending:
        return 0
    client = VLLMClient(base_url=base_url, model=model, max_tokens=1200)
    extractor = QwenExtractor(client, name=system_name)
    stamped = datetime.now(timezone.utc).isoformat()
    lock = threading.Lock()
    failures = 0

    def one(paper) -> tuple[list[dict], bool]:
        document = _document(paper)
        record = None
        delay = 2.0
        last: Exception | None = None
        for _ in range(4):
            try:
                record = extractor.extract(document, stamped)
                break
            except (RuntimeError, ValueError) as exc:
                last = exc
                time.sleep(delay)
                delay *= 2
        failed = record is None
        if record is None:
            logging.warning("GPT extraction failed for one paper: %s", type(last).__name__ if last else "unknown")
            record = _empty(paper.paper_id, stamped, system_name)
        verified, verbatim_audits = verify_record(record, document.text)
        gated, role_audits = apply_semantic_roles(verified)
        rows = _rows(verbatim_name, paper, verified, verbatim_audits)
        rows.extend(_rows(role_name, paper, gated, role_audits))
        return rows, failed

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, paper) for paper in pending]
        for future in as_completed(futures):
            rows, failed = future.result()
            with lock:
                _append_predictions(rows)
                failures += int(failed)
                finished += 1
                if finished % 25 == 0 or finished == len(papers):
                    print(f"processed {finished} of {len(papers)}", flush=True)
    return failures


def write_report(papers: list, failures: int | None) -> dict:
    report = score_public_roles(papers, _read_predictions())
    payload = {
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "reference": (
            "Official test splits. A field is correct only when every quoted sentence "
            "aligns to the human role for that field. Development files were not scored."
        ),
        "scored_fields": list(SCORED_FIELDS),
        "papers": len(papers),
        "gpt_failures": failures,
        "systems": report,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--system-name", default="")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    ensure_manifest()
    papers = _load_split("pubmed-200k-rct", "test", RAW / "pubmed200k" / "test.txt", "pubmed")
    papers.extend(_load_split("csabstruct", "test", RAW / "csabstruct" / "test.jsonl", "csabstruct"))
    run_keyword(papers)
    failures = None
    if args.base_url:
        if not args.model:
            raise SystemExit("--model is required with --base-url")
        system_name = args.system_name or args.model.split("/")[-1]
        failures = run_endpoint(papers, max(1, args.workers), args.base_url, args.model, system_name)
    payload = write_report(papers, failures)
    summary = {
        system: {
            "field_precision": scores["field_precision"],
            "field_recall": scores["field_recall"],
            "sentence_precision": scores["sentence_precision"],
            "sentence_recall": scores["sentence_recall"],
            "abstention_accuracy": scores["abstention_accuracy"],
        }
        for system, scores in payload["systems"].items()
    }
    print(json.dumps({"papers": len(papers), "gpt_failures": failures, "systems": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
