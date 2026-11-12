from __future__ import annotations

import re

METHOD_TERMS: tuple[str, ...] = (
    "bm25",
    "dense retrieval",
    "dpr",
    "colbert",
    "contriever",
    "cross-encoder",
    "reranking",
    "hybrid retrieval",
    "graphrag",
    "hyde",
    "query rewriting",
    "chunking",
    "sentence-bert",
    "ragas",
    "faithfulness",
    "hallucination",
    "knowledge graph",
)

OBJECTIVE_RE = re.compile(
    r"\b(we (propose|present|introduce|investigate|study|aim|examine|address)|"
    r"this (paper|study|work) (proposes|presents|investigates|examines|introduces|aims))\b",
    re.IGNORECASE,
)
METHODS_RE = re.compile(
    r"\b(we (use|used|train|trained|fine-tune|finetune|evaluate|evaluated|employ|propose|proposed)|"
    r"our method|the proposed method|baseline)\b",
    re.IGNORECASE,
)
DATA_RE = re.compile(
    r"\b(dataset|corpus|benchmark|annotated|samples|participants|patients|questions)\b",
    re.IGNORECASE,
)
RESULTS_RE = re.compile(
    r"\b(we (find|found|show|showed|demonstrate|demonstrated)|outperform|improves|improved|achieves|achieved)\b",
    re.IGNORECASE,
)
LIMITATIONS_RE = re.compile(
    r"\b(limitation|future work|cannot|fail to|restricted to|we do not)\b",
    re.IGNORECASE,
)
POSITIVE_RE = re.compile(
    r"\b(outperform|improves|improved|superior|better than|increases|increased)\b",
    re.IGNORECASE,
)
NEGATIVE_RE = re.compile(
    r"\b(underperform|fails to|failed to|does not improve|no improvement|worse than|decreases|decreased)\b",
    re.IGNORECASE,
)
