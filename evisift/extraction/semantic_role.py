from __future__ import annotations

import re

from evisift.schema import ANALYSIS_FIELDS, FieldValue, PaperAnalysisRecord, VerificationAudit
from evisift.textutil import normalize_ws

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_PRIOR = re.compile(
    r"\b(?:previous|prior|existing|earlier) (?:approaches|methods|models|work|studies|systems)\b"
    r"|\bmost previous\b",
    re.IGNORECASE,
)
_BACKGROUND = re.compile(
    r"\b(?:have recently attracted|has recently attracted|in recent years|long-standing"
    r"|remains a challenging problem|increasing attention|is essential|is critical)\b",
    re.IGNORECASE,
)
_OWN = re.compile(
    r"\b(?:we|our|ours|this (?:paper|study|work|article)|the proposed|the present (?:study|paper))\b",
    re.IGNORECASE,
)
_OWN_ARTIFACT = re.compile(
    r"\b(?:the|our) (?:framework|model|system|method|approach|pipeline|agent|dataset|benchmark)\b",
    re.IGNORECASE,
)
_LITERATURE_GAP = re.compile(
    r"\b(?:unexplored|future research|future enhancements?|open challenges|these models|other studies|prior to this work)\b",
    re.IGNORECASE,
)
_ROLE = {
    "research_objective": re.compile(
        r"\b(?:propose|proposes|present|presents|introduce|introduces|aim|aims|investigate"
        r"|investigates|explore|explores|examine|examines|study|studies|develop|develops)\b",
        re.IGNORECASE,
    ),
    "methods": re.compile(
        r"\b(?:use|uses|used|employ|employs|train|trained|fine-tune|finetune|retriev"
        r"|pipeline|architecture|algorithm|based on|implement|implements|design|designs"
        r"|develop|develops|combine|combines|integrat|construct|constructs|formulat"
        r"|propose|proposes)\b",
        re.IGNORECASE,
    ),
    "data": re.compile(
        r"\b(?:dataset|corpus|benchmark|testbed|participants|patients|annotated|questions"
        r"|samples|documents|records)\b",
        re.IGNORECASE,
    ),
    "results": re.compile(
        r"\b(?:find|found|show|showed|demonstrate|demonstrated|outperform|achiev|accuracy|improv)\b"
        r"|\d+(?:\.\d+)?\s*%",
        re.IGNORECASE,
    ),
    "limitations": re.compile(
        r"\b(?:limitation|cannot|can not|do not|did not|restricted to|does not solve"
        r"|insufficient|gaps? remain|challenges remain|remains high|incomplete|constraints?"
        r"|further investigation|discrepancies|reliance of this study|lack of feedback)\b",
        re.IGNORECASE,
    ),
}


def _sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE.split(normalize_ws(text)) if part.strip()]
    return [part for part in parts if len(part) >= 15] or ([normalize_ws(text)] if normalize_ws(text) else [])


def _own_work(sentence: str) -> bool:
    return bool(_OWN.search(sentence) or _OWN_ARTIFACT.search(sentence))


def classify_sentence(field_name: str, sentence: str) -> str:
    """Return accept, or the reason the sentence fails its field role."""
    if field_name not in _ROLE:
        raise ValueError(f"Unknown field: {field_name}")
    prior = _PRIOR.search(sentence)
    own = _own_work(sentence)
    if prior and not (own and _ROLE["limitations"].search(sentence)):
        return "prior_work"
    if _LITERATURE_GAP.search(sentence) and field_name == "limitations":
        return "literature_gap"
    if _BACKGROUND.search(sentence) and not own:
        return "background"
    if field_name == "limitations" and _ROLE["limitations"].search(sentence):
        return "accept"
    if not _ROLE[field_name].search(sentence):
        return "wrong_role"
    if field_name == "data" and re.search(r"\d", sentence):
        return "accept"
    if not own:
        return "not_own_work"
    return "accept"


def classify_field(field_name: str, text: str | None) -> tuple[str, str]:
    """Return (accept or abstain, reason).

    Background or prior-work sentences block the field. Another sentence may
    still carry the role when it refers to the paper's own work.
    """
    sentences = _sentences(text or "")
    if not sentences:
        return "abstain", "underspecified"
    reasons = [classify_sentence(field_name, sentence) for sentence in sentences]
    for blocking in ("prior_work", "background", "literature_gap"):
        if blocking in reasons:
            return "abstain", blocking
    if "accept" in reasons:
        return "accept", "role_supported"
    return "abstain", reasons[0]


def apply_semantic_roles(
    record: PaperAnalysisRecord,
) -> tuple[PaperAnalysisRecord, list[VerificationAudit]]:
    """Clear supported fields whose quotes fail the role check."""
    gated = record.model_copy(deep=True)
    audits: list[VerificationAudit] = []
    for field_name in ANALYSIS_FIELDS:
        current = getattr(record, field_name)
        if current.status != "supported" or not current.text:
            audits.append(
                VerificationAudit(
                    paper_id=record.paper_id,
                    extractor=record.extractor,
                    field_name=field_name,
                    decision="left_unknown",
                    reason="Field was already unknown before the role check",
                )
            )
            continue
        outcome, reason = classify_field(field_name, current.text)
        if outcome == "accept":
            audits.append(
                VerificationAudit(
                    paper_id=record.paper_id,
                    extractor=record.extractor,
                    field_name=field_name,
                    decision="supported",
                    reason="Quote refers to the paper's own work and matches the field role",
                )
            )
            continue
        setattr(gated, field_name, FieldValue())
        audits.append(
            VerificationAudit(
                paper_id=record.paper_id,
                extractor=record.extractor,
                field_name=field_name,
                decision="abstained",
                reason=reason,
            )
        )
    return gated, audits
