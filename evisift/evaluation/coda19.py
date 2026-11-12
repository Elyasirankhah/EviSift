from __future__ import annotations

import json
import zipfile
from pathlib import Path

from evisift.evaluation.public_roles import RoleAbstract
from evisift.evaluation.role_baseline import coda_label


def coda_sentence_groups(payload: dict) -> list[list[tuple[str, str]]]:
    """Keep the release's sentence grouping. Segment labels are mapped and not merged."""
    groups: list[list[tuple[str, str]]] = []
    for paragraph in payload.get("abstract") or []:
        for sentence in paragraph.get("sentences") or []:
            segments: list[tuple[str, str]] = []
            for segment in sentence:
                text = str(segment.get("segment_text") or "").strip()
                if not text:
                    continue
                raw = segment.get("crowd_label")
                if raw is None:
                    raise ValueError(f"CODA-19 segment has no crowd label in {payload.get('paper_id')}")
                segments.append((text, coda_label(str(raw))))
            if segments:
                groups.append(segments)
    return groups


def parse_coda_document(payload: dict) -> RoleAbstract | None:
    sentences: list[tuple[str, str]] = []
    for group in coda_sentence_groups(payload):
        sentences.extend(group)
    if not sentences:
        return None
    metadata = payload["metadata"]
    return RoleAbstract(
        paper_id=f"coda:{payload['paper_id']}",
        dataset="coda-19",
        split=str(metadata["coda_data_split"]),
        sentences=tuple(sentences),
    )


def load_coda_split(directory: Path, split: str) -> list[RoleAbstract]:
    papers: list[RoleAbstract] = []
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if str(payload.get("metadata", {}).get("coda_data_split")) != split:
            continue
        paper = parse_coda_document(payload)
        if paper is not None:
            papers.append(paper)
    if not papers:
        raise RuntimeError(f"No CODA-19 {split} abstracts in {directory}")
    return papers


def iter_coda_payloads(archive: Path, split: str):
    """Yield official crowd-label documents. Expert labels are ignored."""
    marker = f"/human_label/{split}/"
    with zipfile.ZipFile(archive) as bundle:
        names = sorted(
            name.replace("\\", "/")
            for name in bundle.namelist()
            if name.replace("\\", "/").endswith(".json")
            and marker in name.replace("\\", "/")
            and "/expert/" not in name.replace("\\", "/")
        )
        for name in names:
            yield json.loads(bundle.read(name))


def load_coda_zip(archive: Path, split: str) -> list[RoleAbstract]:
    """Read one official CODA-19 split from the release zip. Expert labels are ignored."""
    papers: list[RoleAbstract] = []
    for payload in iter_coda_payloads(archive, split):
        paper = parse_coda_document(payload)
        if paper is not None:
            papers.append(paper)
    if not papers:
        raise RuntimeError(f"No CODA-19 {split} abstracts in {archive}")
    return papers
