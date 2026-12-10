"""Fare-rule corpus: the verbatim rule texts of `data/interim/fare_rules.jsonl`, as retrieval passages.

A document is one rule section (an ATPCO category of a GDS fare, an NDC brand description, the Scoot
remarks). Identical texts from different traces are one document that lists every trace, carrier and
fare basis it came from, so a duplicate is never a false negative. Documents are cut into passages of
whole lines up to `max_chars`, small enough for the embedding model; relevance is judged per document.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 900


@dataclass(frozen=True)
class Passage:
    passage_id: str            # "<doc_id>-<chunk index>"
    doc_id: str
    source: str                # amadeus_gds | amadeus_ndc | scoot
    category: str              # ATPCO code ("16", "31", ...), "brand" or "remark"
    title: str
    text: str
    carriers: tuple[str, ...]
    fare_bases: tuple[str, ...]
    traces: tuple[str, ...]

    @property
    def search_text(self) -> str:
        return f"{self.title}\n{self.text}" if self.title else self.text


def doc_id(source: str, category: str, title: str | None, text: str) -> str:
    key = "\x1f".join((source, category, title or "", text))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def load_records(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _chunks(text: str, max_chars: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    for line in text.split("\n"):
        if current and len("\n".join([*current, line])) > max_chars:
            chunks.append("\n".join(current))
            current = []
        current.append(line)
    if current:
        chunks.append("\n".join(current))
    return chunks


def build_corpus(records: list[dict], max_chars: int = MAX_CHARS) -> list[Passage]:
    docs: dict[str, dict] = {}
    for record in records:
        if record.get("status") != "ok":
            continue
        for section in record["sections"]:
            key = doc_id(record["source"], section["category"], section.get("title"), section["text"])
            doc = docs.setdefault(key, {"source": record["source"], "category": section["category"],
                                        "title": section.get("title") or "", "text": section["text"],
                                        "carriers": set(), "fare_bases": set(), "traces": set()})
            doc["carriers"].update(c for c in [record.get("carrier")] if c)
            doc["fare_bases"].update(f for f in [record.get("fare_basis")] if f)
            doc["traces"].add(record["trace_id"])
    passages = []
    for key, doc in sorted(docs.items(), key=lambda item: (item[1]["source"], item[1]["category"], item[0])):
        for k, chunk in enumerate(_chunks(doc["text"], max_chars)):
            passages.append(Passage(passage_id=f"{key}-{k}", doc_id=key, source=doc["source"],
                                    category=doc["category"], title=doc["title"], text=chunk,
                                    carriers=tuple(sorted(doc["carriers"])),
                                    fare_bases=tuple(sorted(doc["fare_bases"])), traces=tuple(sorted(doc["traces"]))))
    return passages
