from __future__ import annotations

import json
import os
import re
from typing import Protocol

import httpx

from evisift.schema import EvidenceSpan, FieldValue, PaperAnalysisRecord, SourceDocument

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_SYSTEM = """You extract a scientific evidence record.
Rules:
- Use only the source text.
- Each evidence passage must be an exact contiguous copy from the source.
- If the source does not state a field, set text to null and passages to an empty list.
- Do not infer sample sizes, datasets, metrics, or limitations.
- Return one JSON object and nothing else.
"""


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class VLLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("EVISIFT_VLLM_BASE_URL") or "http://127.0.0.1:8000/v1").rstrip("/")
        self.model = model or os.environ.get("EVISIFT_MODEL") or "Qwen/Qwen3-14B"
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> str:
        if "api.openai.com" in self.base_url:
            raise RuntimeError("This client does not call the OpenAI API.")
        body: dict = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                json=body,
                timeout=180.0,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Model endpoint failed at {self.base_url} for {self.model}.") from exc
        payload = response.json()
        return payload["choices"][0]["message"]["content"]


def parse_model_json(text: str) -> dict:
    cleaned = _THINK.sub("", text).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Model response did not contain a JSON object")
    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Model JSON must be an object")
    return parsed


def _as_field(raw: object) -> FieldValue:
    if not isinstance(raw, dict):
        return FieldValue()
    text = raw.get("text")
    if text is not None:
        text = str(text).strip() or None
    evidence: list[EvidenceSpan] = []
    for item in raw.get("passages") or []:
        if not isinstance(item, dict) or not item.get("passage"):
            continue
        page = item.get("page")
        evidence.append(
            EvidenceSpan(
                section=item.get("section"),
                page=page if isinstance(page, int) else None,
                passage=str(item["passage"]),
            )
        )
    status = "supported" if text and evidence else "unknown"
    if not text:
        evidence = []
        status = "unknown"
    return FieldValue(text=text, evidence=evidence, status=status)


class QwenExtractor:
    def __init__(self, client: LLMClient | None = None, name: str = "qwen") -> None:
        self.client = client or VLLMClient()
        self.name = name

    def extract(self, document: SourceDocument, extracted_at: str) -> PaperAnalysisRecord:
        source = document.text[:24000]
        user = (
            f"Title: {document.title}\n"
            f"Source kind: {document.source_kind}\n\n"
            "Return JSON with keys research_objective, methods, data, results, limitations. "
            "Each key is an object with text and passages. "
            "Each passage object has section, page, and passage.\n\n"
            f"SOURCE:\n{source}"
        )
        parsed = parse_model_json(self.client.complete(_SYSTEM, user))
        return PaperAnalysisRecord(
            paper_id=document.paper_id,
            extractor=self.name,
            source_kind=document.source_kind,
            extracted_at=extracted_at,
            research_objective=_as_field(parsed.get("research_objective")),
            methods=_as_field(parsed.get("methods")),
            data=_as_field(parsed.get("data")),
            results=_as_field(parsed.get("results")),
            limitations=_as_field(parsed.get("limitations")),
        )
