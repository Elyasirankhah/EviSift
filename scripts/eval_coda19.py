from __future__ import annotations

import json
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.coda19 import load_coda_split  # noqa: E402
from evisift.evaluation.public_roles import score_public_roles  # noqa: E402
from evisift.evaluation.role_baseline import CODA_TO_ROLE, build_field_rows  # noqa: E402
from scripts.train_role_baseline import (  # noqa: E402
    MODEL_ROOT,
    SEED,
    TRANSFER_ROOT,
    VARIANTS,
    predict_probabilities,
    write_json,
)

ZIP_URL = "https://raw.githubusercontent.com/windx0303/CODA-19/master/data/CODA19_v1_20200504.zip"
RAW = ROOT / "data" / "raw" / "public_roles" / "coda19"
REPORT = ROOT / "data" / "reports" / "coda19_evaluation.json"


def ensure_test_dir() -> Path:
    target = RAW / "test"
    if any(target.glob("*.json")):
        return target
    archive = RAW / "CODA19_v1_20200504.zip"
    RAW.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print("downloading CODA-19", flush=True)
        request = urllib.request.Request(ZIP_URL, headers={"User-Agent": "evisift-role-baseline"})
        with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as handle:
            handle.write(response.read())
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            normalized = name.replace("\\", "/")
            if not normalized.endswith(".json"):
                continue
            if "/human_label/test/" not in normalized or "/expert/" in normalized:
                continue
            destination = target / Path(normalized).name
            destination.write_bytes(bundle.read(name))
    return target


def locked_threshold(path: Path, kind: str) -> float:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if kind == "mixed":
        return float(payload["choices"]["scibert-context"]["top1"]["threshold"])
    return float(payload["threshold"])


def checkpoints() -> list[dict]:
    specs = (
        {
            "name": "mixed-context-top1",
            "checkpoint": MODEL_ROOT / "scibert-context" / "best",
            "threshold_file": MODEL_ROOT / "thresholds.json",
            "kind": "mixed",
        },
        {
            "name": "pubmed-context-top1",
            "checkpoint": TRANSFER_ROOT / "pubmed" / "scibert-context" / "best",
            "threshold_file": TRANSFER_ROOT / "pubmed" / "threshold.json",
            "kind": "single",
        },
        {
            "name": "csabstruct-context-top1",
            "checkpoint": TRANSFER_ROOT / "csabstruct" / "scibert-context" / "best",
            "threshold_file": TRANSFER_ROOT / "csabstruct" / "threshold.json",
            "kind": "single",
        },
        {
            "name": "pubmed-size-matched-context-top1",
            "checkpoint": TRANSFER_ROOT / "pubmed-size-matched" / "scibert-context" / "best",
            "threshold_file": TRANSFER_ROOT / "pubmed-size-matched" / "threshold.json",
            "kind": "single",
        },
    )
    ready = []
    for spec in specs:
        if spec["checkpoint"].exists() and spec["threshold_file"].exists():
            ready.append(spec)
        else:
            print(f"skip {spec['name']}: checkpoint or threshold is not on this machine", flush=True)
    return ready


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CODA-19 scoring needs the cluster GPU. This process has no CUDA device.")
    papers = load_coda_split(ensure_test_dir(), "test")
    if any(paper.split != "test" for paper in papers):
        raise SystemExit("CODA-19 loader returned a non-test abstract")
    print(f"CODA-19 test abstracts {len(papers)}", flush=True)
    ready = checkpoints()
    if not ready:
        raise SystemExit("No frozen checkpoints were found.")
    spec = next(item for item in VARIANTS if item["name"] == "scibert-context")
    device = torch.device("cuda")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rows = []
    recorded = []
    for item in ready:
        threshold = locked_threshold(item["threshold_file"], item["kind"])
        tokenizer = AutoTokenizer.from_pretrained(item["checkpoint"])
        model = AutoModelForSequenceClassification.from_pretrained(item["checkpoint"]).to(device)
        probabilities, _gold, _pred = predict_probabilities(
            model, tokenizer, papers, True, spec["max_length"], spec["batch_size"], device
        )
        rows.extend(build_field_rows(papers, probabilities, threshold, "top1", item["name"]))
        recorded.append({"name": item["name"], "threshold": threshold, "checkpoint": str(item["checkpoint"])})
        print(f"{item['name']}: using locked threshold {threshold}", flush=True)
        del model
        torch.cuda.empty_cache()
    scores = score_public_roles(papers, rows, bootstrap_samples=1000, seed=SEED)
    print(f"{'system':36} {'precision':>10} {'recall':>8} {'f1':>8}", flush=True)
    for name, summary in scores.items():
        print(
            f"{name:36} {summary['field_precision']!s:>10} {summary['field_recall']!s:>8} {summary['field_f1']!s:>8}",
            flush=True,
        )
    write_json(
        REPORT,
        {
            "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "label_map": CODA_TO_ROLE,
            "unit": "CODA-19 text segment, with the previous and next segment as context",
            "gold": "Official test split, crowd majority labels. Thresholds were not fit on CODA-19.",
            "models": recorded,
            "scores": scores,
        },
    )
    print(f"wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
