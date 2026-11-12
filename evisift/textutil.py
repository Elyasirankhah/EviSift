from __future__ import annotations

import re

_DOI_PREFIXES = (
    "https://doi.org/",
    "http://doi.org/",
    "https://dx.doi.org/",
    "http://dx.doi.org/",
    "doi:",
)

_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_TOKEN = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    value = doi.strip().lower()
    for prefix in _DOI_PREFIXES:
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    value = value.strip().strip(".")
    return value or None


def title_key(title: str | None) -> str:
    if not title:
        return ""
    return _NON_ALNUM.sub("", title.lower())


def normalize_ws(text: str | None) -> str:
    if not text:
        return ""
    return _WS.sub(" ", text).strip()


def tokens(text: str | None) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def token_f1(left: str | None, right: str | None) -> float:
    a = set(tokens(left))
    b = set(tokens(right))
    if not a or not b:
        return 0.0
    overlap = len(a & b)
    if overlap == 0:
        return 0.0
    precision = overlap / len(a)
    recall = overlap / len(b)
    return 2 * precision * recall / (precision + recall)


def reconstruct_abstract(inverted: dict | None) -> str | None:
    """Rebuild an OpenAlex abstract from its inverted index."""
    if not inverted:
        return None
    positions: list[tuple[int, str]] = []
    for word, indexes in inverted.items():
        if not isinstance(indexes, list):
            continue
        for index in indexes:
            if isinstance(index, int):
                positions.append((index, str(word)))
    if not positions:
        return None
    positions.sort(key=lambda item: item[0])
    text = normalize_ws(" ".join(word for _, word in positions))
    return text or None


def split_sentences(text: str | None) -> list[str]:
    cleaned = normalize_ws(text)
    if not cleaned:
        return []
    parts = _SENTENCE.split(cleaned)
    return [part.strip() for part in parts if len(part.strip()) >= 40]


def canon_openalex_id(value: str) -> str:
    raw = value.strip()
    if re.fullmatch(r"W\d+", raw):
        return f"https://openalex.org/{raw}"
    if re.fullmatch(r"https://openalex.org/W\d+", raw):
        return raw
    raise ValueError(f"Not an OpenAlex work id: {value}")


def like_escape(token: str) -> str:
    return token.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
