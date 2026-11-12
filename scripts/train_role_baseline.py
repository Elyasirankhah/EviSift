from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.public_roles import (  # noqa: E402
    FIELD_LABELS,
    file_sha256,
    parse_csabstruct,
    parse_pubmed,
    score_public_roles,
)
from evisift.evaluation.role_baseline import (  # noqa: E402
    THRESHOLDS,
    assert_dev_only,
    assert_splits_disjoint,
    assert_train_only,
    build_field_rows,
    canonical_label,
    choose_threshold,
    classification_report,
    collect_examples,
    labels_present,
    match_sentence_count,
)

RAW = ROOT / "data" / "raw" / "public_roles"
MANIFEST = ROOT / "data" / "gold" / "public_role_manifest.json"
MODEL_ROOT = ROOT / "data" / "models" / "role_baseline"
REPORT = ROOT / "data" / "reports" / "role_classifier_baseline.json"
TRANSFER_ROOT = ROOT / "data" / "models" / "role_transfer"
TRANSFER_REPORT = ROOT / "data" / "reports" / "role_transfer_evaluation.json"
SIZE_REPORT = ROOT / "data" / "reports" / "role_size_matched_evaluation.json"
CLEAN_REPORT = ROOT / "data" / "reports" / "role_cleaned_retrain.json"
PREDICTIONS = ROOT / "data" / "reports" / "role_classifier_predictions.jsonl"
REFERENCE = ROOT / "data" / "reports" / "public_role_predictions.jsonl"
PUBMED_TRAIN_URL = (
    "https://github.com/Franck-Dernoncourt/pubmed-rct/raw/master/PubMed_200k_RCT/train.7z"
)
MODEL_NAME = "allenai/scibert_scivocab_uncased"
REFERENCE_SYSTEMS = (
    "keyword",
    "keyword-role",
    "qwen2.5-14b-verbatim",
    "qwen2.5-14b-role",
    "llama3.1-8b-verbatim",
    "llama3.1-8b-role",
)
VARIANTS = (
    {"name": "scibert-sentence", "contextual": False, "max_length": 128, "batch_size": 32},
    {"name": "scibert-context", "contextual": True, "max_length": 256, "batch_size": 16},
)
FROZEN_FILES = {
    ("pubmed-200k-rct", "dev"): RAW / "pubmed200k" / "dev.txt",
    ("pubmed-200k-rct", "test"): RAW / "pubmed200k" / "test.txt",
    ("csabstruct", "train"): RAW / "csabstruct" / "train.jsonl",
    ("csabstruct", "dev"): RAW / "csabstruct" / "dev.jsonl",
    ("csabstruct", "test"): RAW / "csabstruct" / "test.jsonl",
}
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
SEED = 0


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def verify_frozen_files() -> dict:
    if not MANIFEST.exists():
        raise SystemExit(f"Missing frozen manifest: {MANIFEST}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for item in manifest["sources"]:
        path = FROZEN_FILES.get((item["dataset"], item["split"]))
        if path is None:
            continue
        if not path.exists():
            raise SystemExit(f"Missing dataset file: {path}")
        digest = file_sha256(str(path))
        if digest != item["sha256"]:
            raise SystemExit(f"Frozen {item['dataset']} {item['split']} file changed.")
    return manifest


def ensure_pubmed_train() -> Path:
    target = RAW / "pubmed200k" / "train.txt"
    if target.exists() and target.stat().st_size > 1_000_000:
        return target
    archive = RAW / "pubmed200k" / "train.7z"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print("downloading PubMed 200k RCT train.7z", flush=True)
        temporary = archive.with_suffix(".7z.partial")
        request = urllib.request.Request(PUBMED_TRAIN_URL, headers={"User-Agent": "evisift-role-baseline"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            downloaded = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if downloaded // (20 * 1024 * 1024) != (downloaded - len(chunk)) // (20 * 1024 * 1024):
                    print(f"downloaded {downloaded // (1024 * 1024)} MB", flush=True)
        os.replace(temporary, archive)
    if archive.read_bytes()[:6] != b"7z\xbc\xaf'\x1c":
        archive.unlink(missing_ok=True)
        raise SystemExit("The PubMed training download is not a 7z archive.")
    work = RAW / "pubmed200k" / "_train_extract"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    seven = shutil.which("7z") or shutil.which("7za")
    if seven:
        subprocess.check_call([seven, "x", "-y", f"-o{work}", str(archive)])
    else:
        import py7zr

        with py7zr.SevenZipFile(archive, "r") as handle:
            handle.extractall(work)
    matches = list(work.rglob("train.txt"))
    if len(matches) != 1:
        raise SystemExit(f"Expected one train.txt in the archive, found {len(matches)}")
    shutil.move(str(matches[0]), target)
    shutil.rmtree(work)
    return target


def load_split(dataset: str, split: str):
    path = FROZEN_FILES[(dataset, split)]
    text = path.read_text(encoding="utf-8")
    if dataset == "pubmed-200k-rct":
        return parse_pubmed(text, split)
    return parse_csabstruct(text, split)


def load_train_and_dev():
    pubmed_train = parse_pubmed(ensure_pubmed_train().read_text(encoding="utf-8"), "train")
    if len(pubmed_train) < 100_000:
        raise SystemExit(
            f"PubMed training file has {len(pubmed_train)} abstracts. "
            "The designated PubMed 200k RCT training split is larger than 100,000."
        )
    papers = {
        "train": pubmed_train + load_split("csabstruct", "train"),
        "dev": load_split("pubmed-200k-rct", "dev") + load_split("csabstruct", "dev"),
    }
    assert_train_only(papers["train"])
    assert_dev_only(papers["dev"])
    return papers


def set_seed(seed: int) -> None:
    random.seed(seed)
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_names_from(model) -> list[str]:
    mapping = model.config.id2label
    names = []
    for index in range(model.config.num_labels):
        name = mapping.get(index, mapping.get(str(index)))
        if name is None:
            raise RuntimeError("Checkpoint is missing label names")
        names.append(name)
    return names


def run_epoch(model, loader, optimizer, scaler, criterion, device, use_fp16: bool, dtype) -> float:
    import torch

    model.train()
    total = 0.0
    seen = 0
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, start=1):
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_fp16 or dtype is torch.bfloat16):
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).logits
        loss = criterion(logits.float(), batch["labels"])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        total += float(loss.item()) * batch["labels"].shape[0]
        seen += int(batch["labels"].shape[0])
        if step % 200 == 0:
            print(f"  step {step} loss {total / seen:.4f} sentences {seen}", flush=True)
    return total / seen if seen else 0.0


def predict_probabilities(model, tokenizer, papers, contextual: bool, max_length: int, batch_size: int, device):
    import torch

    class_names = class_names_from(model)
    texts, gold = collect_examples(papers, contextual, tokenizer.sep_token or "[SEP]")
    predicted: list[str] = []
    flat: list[dict[str, float]] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(
                texts[start : start + batch_size],
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1).float().cpu()
            winners = probabilities.argmax(dim=-1).tolist()
            predicted.extend(class_names[index] for index in winners)
            for row in probabilities.tolist():
                flat.append({label: float(value) for label, value in zip(class_names, row, strict=True)})
            if start and start % 20000 < batch_size:
                print(f"  predicted {start + len(winners)} / {len(texts)}", flush=True)
    per_paper: list[list[dict[str, float]]] = []
    offset = 0
    for paper in papers:
        count = len(paper.sentences)
        per_paper.append(flat[offset : offset + count])
        offset += count
    return per_paper, gold, predicted


def fit_variant(
    spec: dict,
    train_papers,
    dev_papers,
    epochs: int,
    seed: int,
    model_dir: Path | None = None,
) -> dict:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    assert_train_only(train_papers)
    assert_dev_only(dev_papers)
    name = spec["name"]
    variant_dir = model_dir or (MODEL_ROOT / name)
    progress_path = variant_dir / "progress.json"
    progress = (
        json.loads(progress_path.read_text(encoding="utf-8"))
        if progress_path.exists()
        else {"epochs_done": 0, "best_dev_macro_f1": None, "best_epoch": None}
    )
    best_dir = variant_dir / "best"
    last_dir = variant_dir / "last"
    if progress["epochs_done"] >= epochs and best_dir.exists():
        print(f"{name}: {epochs} epochs already saved, loading the best checkpoint", flush=True)
        return {"name": name, "checkpoint": str(best_dir), **progress}

    base = spec.get("model_name", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(base)
    if progress["epochs_done"] > 0:
        if not last_dir.exists():
            raise SystemExit(f"{name} has progress but no last checkpoint. Remove {progress_path} to start over.")
        model = AutoModelForSequenceClassification.from_pretrained(last_dir)
        present = class_names_from(model)
    else:
        present = labels_present(train_papers)
        model = AutoModelForSequenceClassification.from_pretrained(
            base,
            num_labels=len(present),
            id2label={index: label for index, label in enumerate(present)},
            label2id={label: index for index, label in enumerate(present)},
        )
    device = torch.device("cuda")
    model.to(device)
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
    except TypeError:
        scaler = torch.cuda.amp.GradScaler(enabled=not use_bf16)

    texts, gold = collect_examples(train_papers, spec["contextual"], tokenizer.sep_token or "[SEP]")
    label_ids = [present.index(label) for label in gold]
    counts = Counter(gold)
    total = sum(counts.values())
    weights = torch.tensor(
        [total / (len(present) * counts[label]) for label in present],
        dtype=torch.float32,
        device=device,
    )
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    class TextSet(Dataset):
        def __init__(self):
            self.texts = texts
            self.labels = label_ids

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, index):
            return self.texts[index], self.labels[index]

    def collate(batch):
        batch_texts, batch_labels = zip(*batch, strict=True)
        encoded = tokenizer(
            list(batch_texts),
            truncation=True,
            padding=True,
            max_length=spec["max_length"],
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(batch_labels)
        return encoded

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TextSet(),
        batch_size=spec["batch_size"],
        shuffle=True,
        generator=generator,
        collate_fn=collate,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_f1 = -1.0 if progress["best_dev_macro_f1"] is None else float(progress["best_dev_macro_f1"])
    print(
        f"{name}: train sentences {len(texts)} labels {dict(counts)} "
        f"resume epoch {progress['epochs_done'] + 1}",
        flush=True,
    )
    for epoch in range(progress["epochs_done"], epochs):
        loss = run_epoch(model, loader, optimizer, scaler, criterion, device, not use_bf16, dtype)
        _per_paper, dev_gold, dev_pred = predict_probabilities(
            model, tokenizer, dev_papers, spec["contextual"], spec["max_length"], spec["batch_size"], device
        )
        dev_report = classification_report(dev_gold, dev_pred, present)
        dev_f1 = dev_report["macro_f1"] or 0.0
        print(
            f"{name}: epoch {epoch + 1} loss {loss:.4f} development macro F1 {dev_f1:.4f}",
            flush=True,
        )
        model.save_pretrained(last_dir)
        tokenizer.save_pretrained(last_dir)
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            progress["best_epoch"] = epoch + 1
            progress["best_dev_macro_f1"] = dev_f1
        progress["epochs_done"] = epoch + 1
        write_json(progress_path, progress)
    del model
    torch.cuda.empty_cache()
    return {
        "name": name,
        "checkpoint": str(best_dir),
        "train_sentences": len(texts),
        "label_counts": dict(counts),
        **progress,
    }


def sentence_reports(papers, gold, predicted, labels) -> dict:
    grouped: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    offset = 0
    for paper in papers:
        count = len(paper.sentences)
        grouped[paper.dataset][0].extend(gold[offset : offset + count])
        grouped[paper.dataset][1].extend(predicted[offset : offset + count])
        offset += count
    return {
        "overall": classification_report(gold, predicted, labels),
        "by_dataset": {
            dataset: classification_report(items, guesses, labels)
            for dataset, (items, guesses) in sorted(grouped.items())
        },
    }


def coverage_curve(papers, probabilities, policy: str, system: str, locked: float) -> list[dict]:
    curve = []
    fields = len(papers) * 3
    for threshold in THRESHOLDS:
        rows = build_field_rows(papers, probabilities, threshold, policy, system)
        summary = score_public_roles(papers, rows, bootstrap_samples=0)[system]
        curve.append(
            {
                "threshold": threshold,
                "locked_choice": threshold == locked,
                "field_precision": summary["field_precision"],
                "field_recall": summary["field_recall"],
                "field_f1": summary["field_f1"],
                "sentence_recall": summary["sentence_recall"],
                "accepted_fields": summary["accepted_fields"],
                "coverage": round(summary["accepted_fields"] / fields, 4) if fields else None,
            }
        )
    return curve


def load_reference(test_ids: set[str]) -> list[dict]:
    if not REFERENCE.exists():
        print("stored extractor predictions were not found; comparison will include the classifier only", flush=True)
        return []
    lines = REFERENCE.read_text(encoding="utf-8").splitlines()
    rows = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                continue
            raise
        if row.get("system") in REFERENCE_SYSTEMS and row.get("paper_id") in test_ids and row.get("field") in FIELD_LABELS:
            rows.append(row)
    return rows


def print_table(scores: dict) -> None:
    print(f"{'system':32} {'precision':>10} {'recall':>8} {'f1':>8} {'sent_r':>8} {'kept':>8}", flush=True)
    for name, summary in scores.items():
        print(
            f"{name:32} {summary['field_precision']!s:>10} {summary['field_recall']!s:>8} "
            f"{summary['field_f1']!s:>8} {summary['sentence_recall']!s:>8} {summary['accepted_fields']!s:>8}",
            flush=True,
        )


def evaluate(train_info: list[dict], train_papers, dev_papers, epochs: int) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda")
    specs = {item["name"]: item for item in VARIANTS}
    locked = {}
    for info in train_info:
        spec = specs[info["name"]]
        tokenizer = AutoTokenizer.from_pretrained(info["checkpoint"])
        model = AutoModelForSequenceClassification.from_pretrained(info["checkpoint"]).to(device)
        probabilities, _gold, _pred = predict_probabilities(
            model, tokenizer, dev_papers, spec["contextual"], spec["max_length"], spec["batch_size"], device
        )
        choices = {}
        for policy in ("top1", "all"):
            choice = choose_threshold(dev_papers, probabilities, policy, f"{spec['name']}-{policy}")
            choices[policy] = {
                "threshold": choice["threshold"],
                "selection_score": choice["selection_score"],
                "development_field_f1": choice["development"]["field_f1"],
                "development_field_precision": choice["development"]["field_precision"],
                "development_field_recall": choice["development"]["field_recall"],
            }
            print(
                f"{spec['name']} {policy}: development threshold {choice['threshold']} "
                f"field F1 {choice['development']['field_f1']}",
                flush=True,
            )
        locked[spec["name"]] = choices
        del model
        torch.cuda.empty_cache()
    write_json(
        MODEL_ROOT / "thresholds.json",
        {"epochs": epochs, "learning_rate": LEARNING_RATE, "choices": locked},
    )

    test_papers = load_split("pubmed-200k-rct", "test") + load_split("csabstruct", "test")
    if any(paper.split != "test" for paper in test_papers):
        raise SystemExit("Test loader returned a non-test abstract")
    assert_splits_disjoint(train_papers, dev_papers, test_papers)

    rows = []
    sentence_results = {}
    curves = {}
    for info in train_info:
        spec = specs[info["name"]]
        tokenizer = AutoTokenizer.from_pretrained(info["checkpoint"])
        model = AutoModelForSequenceClassification.from_pretrained(info["checkpoint"]).to(device)
        probabilities, gold, predicted = predict_probabilities(
            model, tokenizer, test_papers, spec["contextual"], spec["max_length"], spec["batch_size"], device
        )
        names = class_names_from(model)
        sentence_results[spec["name"]] = sentence_reports(test_papers, gold, predicted, names)
        print(
            f"{spec['name']}: test sentence accuracy {sentence_results[spec['name']]['overall']['accuracy']} "
            f"macro F1 {sentence_results[spec['name']]['overall']['macro_f1']}",
            flush=True,
        )
        choices = locked[spec["name"]]
        rows.extend(build_field_rows(test_papers, probabilities, 0.0, "top1", f"{spec['name']}-always"))
        for policy in ("top1", "all"):
            rows.extend(
                build_field_rows(
                    test_papers,
                    probabilities,
                    choices[policy]["threshold"],
                    policy,
                    f"{spec['name']}-{policy}",
                )
            )
        curves[spec["name"]] = coverage_curve(
            test_papers,
            probabilities,
            "top1",
            f"{spec['name']}-curve",
            choices["top1"]["threshold"],
        )
        del model
        torch.cuda.empty_cache()

    reference = load_reference({paper.paper_id for paper in test_papers})
    scores = score_public_roles(test_papers, rows + reference, bootstrap_samples=1000, seed=SEED)
    print_table(scores)
    label_counts = Counter(
        canonical_label(label)
        for paper in train_papers
        for _sentence, label in paper.sentences
    )
    report = {
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "model_name": MODEL_NAME,
        "gold_standards": {
            "pubmed-200k-rct": "Section headings of structured abstracts, released with the corpus.",
            "csabstruct": "Sentence labels assigned by human annotators.",
        },
        "protocol": (
            "Weights are fit on the official training splits. The best epoch and the "
            "abstention threshold are chosen on the official development splits and "
            "written to disk before the official test split is scored. The test curve "
            "is descriptive and does not change the locked threshold. This test split "
            "was already inspected while diagnosing the cue-based role filter, so the "
            "result is a diagnostic evaluation on that existing test."
        ),
        "hyperparameters": {
            "epochs": epochs,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "seed": SEED,
            "variants": list(VARIANTS),
            "resumed_epochs_start_from_saved_weights_with_a_fresh_optimizer": True,
        },
        "train_label_counts": dict(label_counts),
        "checkpoints": train_info,
        "development_choices": locked,
        "test_sentence_classification": sentence_results,
        "test_field_scores": scores,
        "test_top1_curves": curves,
        "pubmed_train_sha256": file_sha256(str(RAW / "pubmed200k" / "train.txt")),
    }
    write_json(REPORT, report)
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {REPORT}", flush=True)


def domain_splits(domain: str):
    """Training and development abstracts from one corpus."""
    if domain == "csabstruct":
        train = load_split("csabstruct", "train")
        dev = load_split("csabstruct", "dev")
    elif domain == "pubmed":
        train = parse_pubmed(ensure_pubmed_train().read_text(encoding="utf-8"), "train")
        if len(train) < 100_000:
            raise SystemExit(
                f"PubMed training file has {len(train)} abstracts. "
                "The designated PubMed 200k RCT training split is larger than 100,000."
            )
        dev = load_split("pubmed-200k-rct", "dev")
    else:
        raise SystemExit(f"Unknown training domain: {domain}")
    assert_train_only(train)
    assert_dev_only(dev)
    return train, dev


def _field_cell(summary: dict) -> dict:
    return {
        "field_precision": summary["field_precision"],
        "field_recall": summary["field_recall"],
        "field_f1": summary["field_f1"],
        "sentence_recall": summary["sentence_recall"],
        "accepted_fields": summary["accepted_fields"],
        "precision_ci": summary.get("precision_ci"),
    }


def score_transfer_checkpoint(info: dict, dev_papers, test_papers, threshold: float | None) -> dict:
    """Lock the threshold on this run's development abstracts, then score both test corpora."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    spec = next(item for item in VARIANTS if item["name"] == "scibert-context")
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(info["checkpoint"])
    model = AutoModelForSequenceClassification.from_pretrained(info["checkpoint"]).to(device)
    if threshold is None:
        dev_probs, _gold, _pred = predict_probabilities(
            model, tokenizer, dev_papers, True, spec["max_length"], spec["batch_size"], device
        )
        choice = choose_threshold(dev_papers, dev_probs, "top1", f"{info['name']}-top1")
        threshold = float(choice["threshold"])
        development = {
            "threshold": threshold,
            "field_f1": choice["development"]["field_f1"],
            "field_precision": choice["development"]["field_precision"],
            "field_recall": choice["development"]["field_recall"],
        }
        print(
            f"{info['name']}: development threshold {threshold} field F1 {development['field_f1']}",
            flush=True,
        )
    else:
        development = {"threshold": threshold, "source": "locked mixed-model threshold"}
    write_json(Path(info["checkpoint"]).parent.parent / "threshold.json", development)
    test_probs, _gold, _pred = predict_probabilities(
        model, tokenizer, test_papers, True, spec["max_length"], spec["batch_size"], device
    )
    rows = build_field_rows(test_papers, test_probs, threshold, "top1", info["name"])
    summary = score_public_roles(test_papers, rows, bootstrap_samples=1000, seed=SEED)[info["name"]]
    del model
    torch.cuda.empty_cache()
    return {
        "checkpoint": info,
        "development": development,
        "pooled": _field_cell(summary),
        "by_dataset": {name: _field_cell(block) for name, block in summary["by_dataset"].items()},
    }


def run_transfer(epochs: int) -> None:
    """Train the context classifier on each corpus alone and test both corpora.

    The threshold for a one-corpus model is chosen on that corpus's development
    abstracts. The mixed model is not retrained; its saved threshold is reused.
    """
    context = next(item for item in VARIANTS if item["name"] == "scibert-context")
    test_papers = load_split("pubmed-200k-rct", "test") + load_split("csabstruct", "test")
    results = []
    for domain in ("csabstruct", "pubmed"):
        train_papers, dev_papers = domain_splits(domain)
        assert_splits_disjoint(train_papers, dev_papers, test_papers)
        print(f"{domain}: train abstracts {len(train_papers)} dev abstracts {len(dev_papers)}", flush=True)
        info = fit_variant(
            {**context, "name": f"{domain}-context"},
            train_papers,
            dev_papers,
            epochs,
            SEED,
            TRANSFER_ROOT / domain / "scibert-context",
        )
        info = {**info, "name": f"transfer-{domain}-context-top1", "train_domain": domain}
        results.append(score_transfer_checkpoint(info, dev_papers, test_papers, None))
        write_json(
            TRANSFER_REPORT,
            {
                "protocol": (
                    "Each one-corpus model is fit on that corpus's official training split. "
                    "Its threshold is chosen on that corpus's development split before either "
                    "test split is scored. The mixed model is the finished context checkpoint."
                ),
                "models": results,
            },
        )
        print(f"wrote {TRANSFER_REPORT}", flush=True)
        del train_papers, dev_papers

    mixed_best = MODEL_ROOT / "scibert-context" / "best"
    locked = MODEL_ROOT / "thresholds.json"
    if mixed_best.exists() and locked.exists():
        saved = json.loads(locked.read_text(encoding="utf-8"))
        threshold = float(saved["choices"]["scibert-context"]["top1"]["threshold"])
        mixed_dev = load_split("pubmed-200k-rct", "dev") + load_split("csabstruct", "dev")
        info = {
            "name": "mixed-context-top1",
            "checkpoint": str(mixed_best),
            "train_domain": "mixed",
        }
        results.append(score_transfer_checkpoint(info, mixed_dev, test_papers, threshold))
    print_transfer(results)
    write_json(
        TRANSFER_REPORT,
        {
            "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "protocol": (
                "Computer-science-only and PubMed-only context models are trained separately. "
                "Each threshold is chosen on the development abstracts of the training corpus "
                "and then applied to both official test corpora. The mixed model is not retrained."
            ),
            "models": results,
        },
    )
    print(f"wrote {TRANSFER_REPORT}", flush=True)


def run_size_matched(epochs: int) -> None:
    """Train PubMed context SciBERT on about as many sentences as CSAbstruct train.

    Whole abstracts are kept. The threshold uses the full PubMed development
    split, the same calibration set as the full PubMed model, so training-set
    size is the change under test.
    """
    context = next(item for item in VARIANTS if item["name"] == "scibert-context")
    cs_train = load_split("csabstruct", "train")
    target = sum(len(paper.sentences) for paper in cs_train)
    pubmed_train = parse_pubmed(ensure_pubmed_train().read_text(encoding="utf-8"), "train")
    if len(pubmed_train) < 100_000:
        raise SystemExit(
            f"PubMed training file has {len(pubmed_train)} abstracts. "
            "The designated PubMed 200k RCT training split is larger than 100,000."
        )
    sample = match_sentence_count(pubmed_train, target, SEED)
    dev = load_split("pubmed-200k-rct", "dev")
    test = load_split("pubmed-200k-rct", "test") + load_split("csabstruct", "test")
    assert_train_only(sample)
    assert_dev_only(dev)
    assert_splits_disjoint(sample, dev, test)
    sample_sentences = sum(len(paper.sentences) for paper in sample)
    print(
        f"size match: {len(sample)} PubMed abstracts, {sample_sentences} sentences; "
        f"CSAbstruct train has {len(cs_train)} abstracts and {target} sentences",
        flush=True,
    )
    info = fit_variant(
        {**context, "name": "pubmed-size-matched-context"},
        sample,
        dev,
        epochs,
        SEED,
        TRANSFER_ROOT / "pubmed-size-matched" / "scibert-context",
    )
    info = {**info, "name": "pubmed-size-matched-context-top1", "train_domain": "pubmed-size-matched"}
    result = score_transfer_checkpoint(info, dev, test, None)
    report = {
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "protocol": (
            "PubMed training abstracts are shuffled with seed 0 and taken, whole, "
            "until the sentence count reaches the CSAbstruct training sentence count. "
            "The threshold is chosen on the full PubMed development split. "
            "Both official test corpora are scored after that choice."
        ),
        "csabstruct_train_abstracts": len(cs_train),
        "csabstruct_train_sentences": target,
        "pubmed_sample_abstracts": len(sample),
        "pubmed_sample_sentences": sample_sentences,
        "model": result,
    }
    write_json(SIZE_REPORT, report)
    print_transfer([result])
    print(f"wrote {SIZE_REPORT}", flush=True)


def print_transfer(results: list[dict]) -> None:
    print(f"{'train':16} {'test':22} {'precision':>10} {'recall':>8} {'f1':>8}", flush=True)
    for item in results:
        for dataset, cell in item["by_dataset"].items():
            print(
                f"{item['checkpoint']['train_domain']:16} {dataset:22} "
                f"{cell['field_precision']!s:>10} {cell['field_recall']!s:>8} {cell['field_f1']!s:>8}",
                flush=True,
            )


def run_cleaned(epochs: int) -> None:
    """Retrain the CSAbstruct context model without abstracts that also appear in its test split.

    The new checkpoint is written beside the frozen one. The frozen PubMed and
    mixed checkpoints stay in place. Their corrected scores come from rescoring
    the abstracts that were not in training.
    """
    from evisift.evaluation.clean_splits import fingerprints, without_overlap

    context = next(item for item in VARIANTS if item["name"] == "scibert-context")
    train = load_split("csabstruct", "train")
    dev = load_split("csabstruct", "dev")
    test = load_split("csabstruct", "test")
    pubmed_test = load_split("pubmed-200k-rct", "test")
    test_prints = fingerprints(test)
    clean_train = without_overlap(train, test_prints)
    clean_dev = without_overlap(dev, test_prints)
    clean_test = without_overlap(test, fingerprints(train) | fingerprints(dev))
    assert_train_only(clean_train)
    assert_dev_only(clean_dev)
    assert_splits_disjoint(clean_train, clean_dev, test)
    print(
        f"cleaned CSAbstruct: train {len(train)} -> {len(clean_train)}, "
        f"dev {len(dev)} -> {len(clean_dev)}, test {len(test)} -> {len(clean_test)}",
        flush=True,
    )
    info = fit_variant(
        {**context, "name": "csabstruct-cleaned-context"},
        clean_train,
        clean_dev,
        epochs,
        SEED,
        TRANSFER_ROOT / "csabstruct-cleaned" / "scibert-context",
    )
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    spec = context
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(info["checkpoint"])
    model = AutoModelForSequenceClassification.from_pretrained(info["checkpoint"]).to(device)
    dev_probabilities, _gold, _predicted = predict_probabilities(
        model, tokenizer, clean_dev, True, spec["max_length"], spec["batch_size"], device
    )
    choice = choose_threshold(clean_dev, dev_probabilities, "top1", "csabstruct-cleaned-context-top1")
    threshold = float(choice["threshold"])
    print(f"cleaned development threshold {threshold} field F1 {choice['development']['field_f1']}", flush=True)
    write_json(
        Path(info["checkpoint"]).parent.parent / "threshold.json",
        {
            "threshold": threshold,
            "field_f1": choice["development"]["field_f1"],
            "source": "cleaned CSAbstruct development split",
        },
    )
    scored = {}
    sets = (
        ("official_test", test),
        ("corrected_test", clean_test),
        ("pubmed_test", pubmed_test),
    )
    for name, papers in sets:
        probabilities, _gold, _predicted = predict_probabilities(
            model, tokenizer, papers, True, spec["max_length"], spec["batch_size"], device
        )
        rows = build_field_rows(papers, probabilities, threshold, "top1", "csabstruct-cleaned-context-top1")
        summary = score_public_roles(papers, rows, bootstrap_samples=1000, seed=SEED)["csabstruct-cleaned-context-top1"]
        scored[name] = _field_cell(summary)
        print(
            f"{name:16} P {summary['field_precision']} R {summary['field_recall']} F1 {summary['field_f1']}",
            flush=True,
        )
    del model
    torch.cuda.empty_cache()
    report = {
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "protocol": (
            "The CSAbstruct context model is retrained after removing training and development "
            "abstracts whose text also appears in the CSAbstruct test split. The threshold is "
            "chosen on the cleaned development split before any test split is scored. "
            "official_test scores every official test abstract, including abstracts removed from training. "
            "corrected_test scores abstracts that were in neither the original training file nor the "
            "original development file. Frozen checkpoints are not overwritten."
        ),
        "train_abstracts": len(clean_train),
        "dev_abstracts": len(clean_dev),
        "official_test_abstracts": len(test),
        "corrected_test_abstracts": len(clean_test),
        "development_threshold": threshold,
        "scores": scored,
    }
    write_json(CLEAN_REPORT, report)
    print(f"wrote {CLEAN_REPORT}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--size-matched", action="store_true")
    parser.add_argument("--cleaned", action="store_true")
    args = parser.parse_args()
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("SciBERT training needs the cluster GPU. This process has no CUDA device.")
    print(f"gpu {torch.cuda.get_device_name(0)}", flush=True)
    set_seed(SEED)
    verify_frozen_files()
    if args.transfer:
        run_transfer(args.epochs)
        return
    if args.size_matched:
        run_size_matched(args.epochs)
        return
    if args.cleaned:
        run_cleaned(args.epochs)
        return
    papers = load_train_and_dev()
    print(
        f"train abstracts {len(papers['train'])} dev abstracts {len(papers['dev'])}",
        flush=True,
    )
    trained = [fit_variant(spec, papers["train"], papers["dev"], args.epochs, SEED) for spec in VARIANTS]
    evaluate(trained, papers["train"], papers["dev"], args.epochs)


if __name__ == "__main__":
    main()
