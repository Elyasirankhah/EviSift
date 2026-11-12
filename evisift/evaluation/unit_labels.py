from __future__ import annotations

from evisift.evaluation.public_roles import RoleAbstract
from evisift.evaluation.role_baseline import FIELD_CLASS, canonical_label
from evisift.extraction.qwen_extractor import parse_model_json

LABELS = ("background", "objective", "methods", "results", "conclusions", "other")
_ALIASES = {
    "background": "background",
    "objective": "objective",
    "goal": "objective",
    "method": "methods",
    "methods": "methods",
    "result": "results",
    "results": "results",
    "conclusion": "conclusions",
    "conclusions": "conclusions",
    "other": "other",
}
SYSTEM = """You label each numbered unit of a scientific abstract.
Allowed labels: background, objective, methods, results, conclusions, other.
Use only the unit text. Do not add units and do not skip any.
Return one JSON object and nothing else.
Shape: {"labels": [{"index": 0, "label": "background"}]}
"""


def user_prompt(units: list[str]) -> str:
    body = "\n".join(f"[{index}] {text}" for index, text in enumerate(units))
    return f"Label every unit from 0 to {len(units) - 1}.\n\n{body}"


def parse_unit_labels(text: str, count: int) -> list[str]:
    """Return one canonical label per unit. Raise ValueError when the object is unusable."""
    if count < 1:
        raise ValueError("an abstract needs at least one unit")
    payload = parse_model_json(text)
    raw = payload.get("labels")
    if not isinstance(raw, list):
        raise ValueError("labels must be a list")
    if raw and all(isinstance(item, str) for item in raw):
        if len(raw) != count:
            raise ValueError("string labels do not cover every unit")
        return [_canonical(item) for item in raw]
    found: dict[int, str] = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each label entry must be an object or a string")
        index = item.get("index")
        if isinstance(index, str) and index.strip().isdigit():
            index = int(index.strip())
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("index must be an integer")
        if index in found:
            raise ValueError("duplicate index")
        found[index] = _canonical(item.get("label"))
    if set(found) != set(range(count)):
        raise ValueError("indexes do not cover every unit")
    return [found[index] for index in range(count)]


def field_rows_from_labels(paper: RoleAbstract, labels: list[str], system: str) -> list[dict]:
    if len(labels) != len(paper.sentences):
        raise ValueError(f"Labels are not aligned with {paper.paper_id}")
    rows = []
    for field, role in FIELD_CLASS.items():
        chosen = [index for index, label in enumerate(labels) if label == role][:1]
        passages = [paper.sentences[index][0] for index in chosen]
        rows.append(_row(paper, field, system, passages, chosen))
    return rows


def abstain_field_rows(paper: RoleAbstract, system: str) -> list[dict]:
    return [_row(paper, field, system, [], []) for field in FIELD_CLASS]


def _canonical(label: object) -> str:
    key = str(label or "").strip().lower()
    if key not in _ALIASES:
        raise ValueError(f"unrecognized label: {label}")
    return canonical_label(_ALIASES[key])


def _row(paper: RoleAbstract, field: str, system: str, passages: list[str], chosen: list[int]) -> dict:
    return {
        "system": system,
        "paper_id": paper.paper_id,
        "dataset": paper.dataset,
        "field": field,
        "status": "supported" if passages else "unknown",
        "text": passages[0] if passages else None,
        "passages": passages,
        "unit_indexes": list(chosen),
        "decision": "supported" if passages else "left_unknown",
        "reason": "first labeled unit" if passages else "no unit with this role",
    }
