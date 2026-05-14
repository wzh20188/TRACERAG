from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import load_dataset

from tracerag.retrieval.bm25 import Document
from tracerag.utils.io import read_jsonl, write_jsonl


def _flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return " ".join(_flatten_text(item) for item in value if _flatten_text(item))
    if isinstance(value, dict):
        parts = []
        for key in ("contexts", "context", "sentences", "abstract", "text"):
            if key in value:
                text = _flatten_text(value[key])
                if text:
                    parts.append(text)
        if parts:
            return " ".join(parts)
        return " ".join(_flatten_text(item) for item in value.values() if _flatten_text(item))
    return str(value).strip()


def load_or_prepare_external_corpus(
    hf_id: str,
    subset: str,
    cache_path: str | Path,
    hf_cache_dir: str | Path | None = None,
) -> list[Document]:
    cached_rows = read_jsonl(cache_path)
    if cached_rows:
        return [Document(**row) for row in cached_rows]

    load_kwargs = {}
    if hf_cache_dir is not None:
        load_kwargs["cache_dir"] = str(hf_cache_dir)
    raw_dataset = load_dataset(hf_id, subset, **load_kwargs)
    split_name = "train" if "train" in raw_dataset else next(iter(raw_dataset.keys()))
    rows = raw_dataset[split_name]

    documents: list[Document] = []
    for index, row in enumerate(rows):
        question = _flatten_text(row.get("question"))
        context_text = _flatten_text(row.get("context"))
        long_answer = _flatten_text(row.get("long_answer"))
        parts = []
        if question:
            parts.append(f"Question: {question}")
        if context_text:
            parts.append(f"Abstract: {context_text}")
        if long_answer:
            parts.append(f"Conclusion: {long_answer}")
        text = " ".join(parts).strip()
        if not text:
            continue
        doc_id = str(row.get("pubid") or row.get("pmid") or row.get("id") or f"{subset}-{index}")
        documents.append(Document(doc_id=doc_id, text=text, source_type="pubmed_external_abstract"))

    write_jsonl(cache_path, [{"doc_id": doc.doc_id, "text": doc.text, "source_type": doc.source_type} for doc in documents])
    return documents
