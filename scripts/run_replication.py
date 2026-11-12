from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evisift.evaluation.joint_encoder import encode_paper  # noqa: E402
from evisift.evaluation.reliability import outcomes_at_threshold  # noqa: E402
from evisift.evaluation.replication import compare_corpora, count_array, pack_outcomes  # noqa: E402
from evisift.evaluation.role_baseline import (  # noqa: E402
    build_field_rows,
    canonical_label,
    choose_threshold,
    classification_report,
    labels_present,
    match_sentence_count,
)
from scripts.score_cleaned import load_coda, load_cs  # noqa: E402
from scripts.train_role_baseline import (  # noqa: E402
    RAW,
    SEED,
    assert_dev_only,
    assert_splits_disjoint,
    assert_train_only,
    class_names_from,
    domain_splits,
    fit_variant,
    predict_probabilities,
    set_seed,
    verify_frozen_files,
    write_json,
)
from evisift.evaluation.public_roles import parse_pubmed, score_public_roles  # noqa: E402

CONTROLLED = ROOT / "data" / "models" / "role_controlled"
RUNS = ROOT / "data" / "reports" / "controlled_runs"
REPORT = ROOT / "data" / "reports" / "controlled_annotation_shift.json"
UNIT_CAP = 80
HEAD_DROPOUT = 0.1
BOOTSTRAP = 1000
ARCHES = {
    "scibert-context": {
        "kind": "sentence",
        "model_name": "allenai/scibert_scivocab_uncased",
        "contextual": True,
        "max_length": 256,
        "batch_size": 16,
    },
    "roberta-context": {
        "kind": "sentence",
        "model_name": "roberta-base",
        "contextual": True,
        "max_length": 256,
        "batch_size": 16,
    },
    "scibert-abstract": {
        "kind": "abstract",
        "model_name": "allenai/scibert_scivocab_uncased",
        "max_length": 512,
        "batch_size": 8,
    },
}
PROTOCOL = (
    "Each architecture is trained on CSAbstruct and on one PubMed sample matched "
    "to the CSAbstruct training sentence count. That sample is drawn once with seed 0 "
    "and reused for every training seed, so seeds change initialization and minibatch "
    "order only. The best epoch is chosen by development sentence macro-F1. The field "
    "threshold is chosen on the same development split — the full PubMed development "
    "split for the size-matched model — and written before test scoring. "
    "The seed-mean interval is CSAbstruct field F1 minus size-matched PubMed field F1, "
    "resampling abstracts and training seeds. Each per-seed interval resamples abstracts only. "
    "Frozen checkpoints are not overwritten."
)


def _stamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_list(text: str, allowed: set[str], flag: str) -> list[str]:
    items = [part.strip() for part in text.split(",") if part.strip()]
    unknown = [item for item in items if item not in allowed]
    if unknown or not items:
        raise SystemExit(f"Unknown {flag}: {', '.join(unknown) or '(empty)'}. Choices: {', '.join(sorted(allowed))}")
    return items


def load_eval_sets() -> dict:
    cs = load_cs()
    pubmed = parse_pubmed((RAW / "pubmed200k" / "test.txt").read_text(encoding="utf-8"), "test")
    segments, sentences, stats = load_coda("test")
    sets = {
        "pubmed-200k-rct": pubmed,
        "csabstruct": cs["test"],
        "csabstruct-cleaned": cs["test_clean"],
        "coda-19-segments": segments,
        "coda-19-unanimous-sentences": sentences,
    }
    print(
        "eval abstracts "
        + ", ".join(f"{name} {len(papers)}" for name, papers in sets.items())
        + f"; coda mixed sentences excluded {stats['mixed_sentences_excluded']}",
        flush=True,
    )
    return sets


def load_corpora() -> dict:
    cs_train, cs_dev = domain_splits("csabstruct")
    pubmed_train, pubmed_dev = domain_splits("pubmed")
    target = sum(len(paper.sentences) for paper in cs_train)
    sample = match_sentence_count(pubmed_train, target, SEED)
    del pubmed_train
    print(
        f"size match uses seed {SEED}: {len(sample)} PubMed abstracts, "
        f"{sum(len(paper.sentences) for paper in sample)} sentences; "
        f"CSAbstruct train has {len(cs_train)} abstracts and {target} sentences",
        flush=True,
    )
    return {
        "csabstruct": (cs_train, cs_dev),
        "pubmed-size-matched": (sample, pubmed_dev),
    }


def _cell(summary: dict, macro_f1: float | None) -> dict:
    return {
        "field_precision": summary["field_precision"],
        "field_recall": summary["field_recall"],
        "field_f1": summary["field_f1"],
        "sentence_macro_f1": macro_f1,
        "accepted_fields": summary["accepted_fields"],
        "papers": summary["papers"],
    }


def _score_predictions(papers, probabilities, gold, predicted, label_names, threshold: float, system: str) -> tuple[dict, object]:
    macro = classification_report(gold, predicted, label_names)["macro_f1"]
    rows = build_field_rows(papers, probabilities, threshold, "top1", system)
    summary = score_public_roles(papers, rows, bootstrap_samples=0)[system]
    counts = count_array(pack_outcomes(outcomes_at_threshold(papers, probabilities, threshold)))
    return _cell(summary, macro), counts


def score_sentence(checkpoint: str, spec: dict, dev, eval_sets: dict, system: str) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device)
    names = class_names_from(model)

    def predict(papers):
        return predict_probabilities(
            model, tokenizer, papers, spec["contextual"], spec["max_length"], spec["batch_size"], device
        )

    dev_probs, _gold, _pred = predict(dev)
    choice = choose_threshold(dev, dev_probs, "top1", system)
    threshold = float(choice["threshold"])
    print(f"{system}: development threshold {threshold} field F1 {choice['development']['field_f1']}", flush=True)
    scores = {}
    arrays = {}
    for name, papers in eval_sets.items():
        probabilities, gold, predicted = predict(papers)
        scores[name], arrays[name] = _score_predictions(
            papers, probabilities, gold, predicted, names, threshold, system
        )
        cell = scores[name]
        print(
            f"  {name}: P {cell['field_precision']} R {cell['field_recall']} F1 {cell['field_f1']}",
            flush=True,
        )
    del model
    torch.cuda.empty_cache()
    return {
        "threshold": threshold,
        "development_field_f1": choice["development"]["field_f1"],
        "labels": names,
        "scores": scores,
        "arrays": arrays,
    }


def _token_ids(tokenizer, text: str, cap: int) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=cap)
    return ids or [tokenizer.unk_token_id]


def _windows(tokenizer, papers, label_ids: dict[str, int] | None, max_length: int):
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise SystemExit("This tokenizer has no CLS or SEP token, so it cannot build the joint windows.")
    windows = []
    for paper_index, paper in enumerate(papers):
        texts = [text for text, _label in paper.sentences]
        gold = [canonical_label(label) for _text, label in paper.sentences]
        unit_ids = [_token_ids(tokenizer, text, UNIT_CAP) for text in texts]
        covered = []
        for start, ids, positions in encode_paper(
            unit_ids, max_length, tokenizer.cls_token_id, tokenizer.sep_token_id
        ):
            labels = []
            if label_ids is not None:
                labels = [label_ids.get(gold[start + offset], -100) for offset in range(len(positions))]
            windows.append((paper_index, start, ids, positions, labels))
            covered.extend(range(start, start + len(positions)))
        if covered != list(range(len(texts))):
            raise RuntimeError(f"Joint windows did not cover {paper.paper_id}")
    return windows


def _collate(batch, pad_id: int):
    import torch

    width = max(len(item[2]) for item in batch)
    units = max(len(item[3]) for item in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    positions = torch.full((len(batch), units), -1, dtype=torch.long)
    labels = torch.full((len(batch), units), -100, dtype=torch.long)
    meta = []
    for row, (paper_index, start, ids, spots, targets) in enumerate(batch):
        input_ids[row, : len(ids)] = torch.tensor(ids)
        mask[row, : len(ids)] = 1
        positions[row, : len(spots)] = torch.tensor(spots)
        if targets:
            labels[row, : len(targets)] = torch.tensor(targets)
        meta.append((paper_index, start, len(spots)))
    return input_ids, mask, positions, labels, meta


def _make_head(encoder, hidden: int, n_labels: int):
    import torch

    class JointHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.dropout = torch.nn.Dropout(HEAD_DROPOUT)
            self.classifier = torch.nn.Linear(hidden, n_labels)

        def logits(self, input_ids, attention_mask, positions):
            hidden_states = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            index = positions.clamp(min=0).unsqueeze(-1).expand(-1, -1, hidden_states.size(-1))
            gathered = hidden_states.gather(1, index)
            return self.classifier(self.dropout(gathered))

    return JointHead()


def _save_joint(directory: Path, module, tokenizer, id2label: dict) -> None:
    import torch

    directory.mkdir(parents=True, exist_ok=True)
    module.encoder.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    torch.save(module.classifier.state_dict(), directory / "head.pt")
    write_json(directory / "labels.json", {"id2label": {str(index): label for index, label in id2label.items()}})


def _load_joint(directory: Path, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))["id2label"]
    id2label = {int(index): name for index, name in labels.items()}
    tokenizer = AutoTokenizer.from_pretrained(directory)
    encoder = AutoModel.from_pretrained(directory)
    module = _make_head(encoder, encoder.config.hidden_size, len(id2label))
    try:
        state = torch.load(directory / "head.pt", map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(directory / "head.pt", map_location="cpu")
    module.classifier.load_state_dict(state)
    module.to(device)
    names = [id2label[index] for index in range(len(id2label))]
    return module, tokenizer, names


def _predict_joint(module, tokenizer, papers, max_length: int, batch_size: int, device, label_names: list[str]):
    import torch

    windows = _windows(tokenizer, papers, None, max_length)
    per_paper: list[list[dict[str, float] | None]] = [[None] * len(paper.sentences) for paper in papers]
    module.eval()
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            input_ids, mask, positions, _labels, meta = _collate(windows[start : start + batch_size], tokenizer.pad_token_id)
            logits = module.logits(input_ids.to(device), mask.to(device), positions.to(device))
            probabilities = torch.softmax(logits.float(), dim=-1).cpu()
            for row, (paper_index, unit_start, count) in enumerate(meta):
                for offset in range(count):
                    row_probs = probabilities[row, offset].tolist()
                    per_paper[paper_index][unit_start + offset] = {
                        label: float(value) for label, value in zip(label_names, row_probs, strict=True)
                    }
    if any(item is None for paper in per_paper for item in paper):
        raise RuntimeError("Joint prediction missed a unit")
    gold: list[str] = []
    predicted: list[str] = []
    typed: list[list[dict[str, float]]] = []
    for paper, distributions in zip(papers, per_paper, strict=True):
        rows = []
        for (_text, label), distribution in zip(paper.sentences, distributions, strict=True):
            gold.append(canonical_label(label))
            predicted.append(max(distribution, key=distribution.get))
            rows.append(distribution)
        typed.append(rows)
    return typed, gold, predicted


def fit_joint(spec: dict, train_papers, dev_papers, epochs: int, seed: int, model_dir: Path) -> dict:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoTokenizer

    assert_train_only(train_papers)
    assert_dev_only(dev_papers)
    progress_path = model_dir / "progress.json"
    progress = (
        json.loads(progress_path.read_text(encoding="utf-8"))
        if progress_path.exists()
        else {"epochs_done": 0, "best_dev_macro_f1": None, "best_epoch": None}
    )
    best_dir = model_dir / "best"
    last_dir = model_dir / "last"
    if progress["epochs_done"] >= epochs and (best_dir / "head.pt").exists():
        print(f"{spec['name']}: {epochs} epochs already saved", flush=True)
        return {"name": spec["name"], "checkpoint": str(best_dir), **progress}
    device = torch.device("cuda")
    if progress["epochs_done"] > 0:
        module, tokenizer, names = _load_joint(last_dir, device)
        present = names
    else:
        present = labels_present(train_papers)
        tokenizer = AutoTokenizer.from_pretrained(spec["model_name"])
        if tokenizer.pad_token_id is None:
            raise SystemExit(f"{spec['model_name']} has no pad token")
        encoder = AutoModel.from_pretrained(spec["model_name"])
        module = _make_head(encoder, encoder.config.hidden_size, len(present))
        module.to(device)
    id2label = {index: label for index, label in enumerate(present)}
    label_ids = {label: index for index, label in id2label.items()}
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
    except TypeError:
        scaler = torch.cuda.amp.GradScaler(enabled=not use_bf16)
    train_windows = _windows(tokenizer, train_papers, label_ids, spec["max_length"])
    counts = {label: 0 for label in present}
    for _paper, _start, _ids, _spots, targets in train_windows:
        for target in targets:
            if target >= 0:
                counts[present[target]] += 1
    total = sum(counts.values())
    weights = torch.tensor(
        [total / (len(present) * counts[label]) for label in present], dtype=torch.float32, device=device
    )
    criterion = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=-100)

    class WindowSet(Dataset):
        def __len__(self):
            return len(train_windows)

        def __getitem__(self, index):
            return train_windows[index]

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        WindowSet(),
        batch_size=spec["batch_size"],
        shuffle=True,
        generator=generator,
        collate_fn=lambda batch: _collate(batch, tokenizer.pad_token_id),
    )
    optimizer = torch.optim.AdamW(module.parameters(), lr=2e-5, weight_decay=0.01)
    best_f1 = -1.0 if progress["best_dev_macro_f1"] is None else float(progress["best_dev_macro_f1"])
    print(f"{spec['name']}: train windows {len(train_windows)} labels {counts}", flush=True)
    for epoch in range(progress["epochs_done"], epochs):
        module.train()
        seen = 0
        total_loss = 0.0
        for step, (input_ids, mask, positions, targets, _meta) in enumerate(loader, start=1):
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            positions = positions.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_bf16 or dtype is torch.float16):
                logits = module.logits(input_ids, mask, positions)
            loss = criterion(logits.float().view(-1, len(present)), targets.view(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            units = int((targets != -100).sum().item())
            total_loss += float(loss.item()) * units
            seen += units
            if step % 50 == 0:
                print(f"  step {step} loss {total_loss / seen:.4f} units {seen}", flush=True)
        _probs, dev_gold, dev_pred = _predict_joint(
            module, tokenizer, dev_papers, spec["max_length"], spec["batch_size"], device, present
        )
        dev_f1 = classification_report(dev_gold, dev_pred, present)["macro_f1"] or 0.0
        print(f"{spec['name']}: epoch {epoch + 1} development macro F1 {dev_f1:.4f}", flush=True)
        _save_joint(last_dir, module, tokenizer, id2label)
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            _save_joint(best_dir, module, tokenizer, id2label)
            progress["best_epoch"] = epoch + 1
            progress["best_dev_macro_f1"] = dev_f1
        progress["epochs_done"] = epoch + 1
        write_json(progress_path, progress)
    del module
    torch.cuda.empty_cache()
    return {"name": spec["name"], "checkpoint": str(best_dir), "label_counts": counts, **progress}


def score_joint(checkpoint: str, spec: dict, dev, eval_sets: dict, system: str) -> dict:
    import torch

    device = torch.device("cuda")
    module, tokenizer, names = _load_joint(Path(checkpoint), device)

    def predict(papers):
        return _predict_joint(module, tokenizer, papers, spec["max_length"], spec["batch_size"], device, names)

    dev_probs, _gold, _pred = predict(dev)
    choice = choose_threshold(dev, dev_probs, "top1", system)
    threshold = float(choice["threshold"])
    print(f"{system}: development threshold {threshold} field F1 {choice['development']['field_f1']}", flush=True)
    scores = {}
    arrays = {}
    for name, papers in eval_sets.items():
        probabilities, gold, predicted = predict(papers)
        scores[name], arrays[name] = _score_predictions(
            papers, probabilities, gold, predicted, names, threshold, system
        )
        cell = scores[name]
        print(
            f"  {name}: P {cell['field_precision']} R {cell['field_recall']} F1 {cell['field_f1']}",
            flush=True,
        )
    del module
    torch.cuda.empty_cache()
    return {
        "threshold": threshold,
        "development_field_f1": choice["development"]["field_f1"],
        "labels": names,
        "scores": scores,
        "arrays": arrays,
    }


def _write_run(path: Path, payload: dict, arrays: dict) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, payload)
    np.savez_compressed(path.with_suffix(".npz"), **arrays)


def assemble_report(run_root: Path) -> dict:
    import numpy as np

    grouped: dict[str, dict[str, list]] = {}
    runs = []
    for path in sorted(run_root.glob("*/*/*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        runs.append(payload)
        grouped.setdefault(payload["arch"], {}).setdefault(payload["corpus"], []).append((payload, path.with_suffix(".npz")))
    comparisons = {}
    for arch, corpora in grouped.items():
        names = []
        for corpus_runs in corpora.values():
            for payload, _npz in corpus_runs:
                names.extend(payload["scores"])
        block = {}
        for dataset in dict.fromkeys(names):
            sides = {}
            for corpus in ("csabstruct", "pubmed-size-matched"):
                items = []
                for payload, npz in corpora.get(corpus, []):
                    cell = payload["scores"].get(dataset)
                    if cell is None or not npz.exists():
                        continue
                    with np.load(npz) as data:
                        if dataset not in data.files:
                            continue
                        counts = np.asarray(data[dataset])
                    items.append({"seed": int(payload["seed"]), "field_f1": cell["field_f1"], "counts": counts})
                sides[corpus] = items
            block[dataset] = compare_corpora(sides["csabstruct"], sides["pubmed-size-matched"], BOOTSTRAP, SEED)
        comparisons[arch] = block
    return {"created_at": _stamp(), "protocol": PROTOCOL, "runs": runs, "comparisons": comparisons}


def print_report(report: dict) -> None:
    for arch, block in report["comparisons"].items():
        print(arch, flush=True)
        for dataset, comp in block.items():
            mean = comp["seed_mean"]
            if not mean:
                print(f"  {dataset}: no paired seeds", flush=True)
                continue
            interval = mean["interval_f1"]
            paired = len(comp["paired_seeds"])
            print(
                f"  {dataset}: CS {comp['spread_csabstruct']['mean']} "
                f"size-matched {comp['spread_pubmed_size_matched']['mean']} "
                f"diff {mean['difference_f1']} ({interval['low']} to {interval['high']}) "
                f"CS higher {comp['seeds_cs_higher']}/{paired}",
                flush=True,
            )


def run(arches: list[str], corpora_names: list[str], seeds: list[int], epochs: int, rerun: bool) -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Replication training needs the cluster GPU. This process has no CUDA device.")
    print(f"gpu {torch.cuda.get_device_name(0)}", flush=True)
    verify_frozen_files()
    corpora = load_corpora()
    eval_sets = load_eval_sets()
    held_out = eval_sets["pubmed-200k-rct"] + eval_sets["csabstruct"]
    for train, dev in corpora.values():
        assert_train_only(train)
        assert_dev_only(dev)
        assert_splits_disjoint(train, dev, held_out)
    for arch in arches:
        spec = ARCHES[arch]
        for corpus in corpora_names:
            train, dev = corpora[corpus]
            for seed in seeds:
                system = f"{arch}-{corpus}-seed{seed}"
                run_path = RUNS / arch / corpus / f"seed{seed}.json"
                if run_path.exists() and not rerun:
                    print(f"{system}: scored run already saved", flush=True)
                    continue
                model_dir = CONTROLLED / arch / corpus / f"seed{seed}"
                print(f"{system}: training", flush=True)
                set_seed(seed)
                if spec["kind"] == "sentence":
                    fit_spec = {"name": system, **spec}
                    info = fit_variant(fit_spec, train, dev, epochs, seed, model_dir)
                    scored = score_sentence(info["checkpoint"], spec, dev, eval_sets, system)
                else:
                    info = fit_joint({"name": system, **spec}, train, dev, epochs, seed, model_dir)
                    scored = score_joint(info["checkpoint"], spec, dev, eval_sets, system)
                payload = {
                    "created_at": _stamp(),
                    "arch": arch,
                    "corpus": corpus,
                    "seed": seed,
                    "model_name": spec["model_name"],
                    "kind": spec["kind"],
                    "epochs": epochs,
                    "checkpoint": info["checkpoint"],
                    "train_abstracts": len(train),
                    "train_sentences": sum(len(paper.sentences) for paper in train),
                    "development_threshold": scored["threshold"],
                    "development_field_f1": scored["development_field_f1"],
                    "sentence_labels": scored["labels"],
                    "scores": scored["scores"],
                }
                _write_run(run_path, payload, scored["arrays"])
                print(f"wrote {run_path}", flush=True)
    report = assemble_report(RUNS)
    write_json(REPORT, report)
    print_report(report)
    print(f"wrote {REPORT}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--arch", default="scibert-context,roberta-context,scibert-abstract")
    parser.add_argument("--corpus", default="csabstruct,pubmed-size-matched")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        if not RUNS.exists():
            raise SystemExit(f"No finished runs in {RUNS}")
        report = assemble_report(RUNS)
        write_json(REPORT, report)
        print_report(report)
        print(f"wrote {REPORT}", flush=True)
        return
    seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
    if any(seed < 0 for seed in seeds) or not seeds:
        raise SystemExit("--seeds needs comma-separated non-negative integers, for example 0,1,2")
    arches = _parse_list(args.arch, set(ARCHES), "--arch")
    corpora = _parse_list(args.corpus, {"csabstruct", "pubmed-size-matched"}, "--corpus")
    run(arches, corpora, seeds, args.epochs, args.rerun)


if __name__ == "__main__":
    main()
