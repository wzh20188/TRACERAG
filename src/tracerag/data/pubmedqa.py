from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset

from tracerag.utils.io import ensure_dir, read_jsonl, write_jsonl


VALID_ANSWERS = {"yes", "no", "maybe"}


@dataclass
class PubMedQASample:
    sample_id: str
    question: str
    context_text: str
    answer: str
    long_answer: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_answer(value: Any) -> str:
    if value is None:
        return "maybe"
    answer = str(value).strip().lower()
    if answer not in VALID_ANSWERS:
        for candidate in VALID_ANSWERS:
            if candidate in answer:
                return candidate
        return "maybe"
    return answer


def _flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return " ".join(_flatten_text(item) for item in value if _flatten_text(item))
    if isinstance(value, dict):
        pieces = []
        for key in ("contexts", "context", "sentences", "abstract", "text"):
            if key in value:
                text = _flatten_text(value[key])
                if text:
                    pieces.append(text)
        if pieces:
            return " ".join(pieces)
        return " ".join(_flatten_text(item) for item in value.values() if _flatten_text(item))
    return str(value).strip()


def _normalize_example(example: dict[str, Any], index: int) -> PubMedQASample:
    context_text = ""
    for key in ("context", "contexts", "abstract", "document", "evidence"):
        context_text = _flatten_text(example.get(key))
        if context_text:
            break
    long_answer = _flatten_text(example.get("long_answer") or example.get("final_decision_reasoning"))
    question = _flatten_text(example.get("question") or example.get("query"))
    sample_id = str(
        example.get("pubid")
        or example.get("pmid")
        or example.get("id")
        or example.get("uuid")
        or f"pubmedqa-{index}"
    )
    answer = _normalize_answer(example.get("final_decision") or example.get("answer") or example.get("label"))
    metadata = {
        "meshes": example.get("meshes"),
        "labels": example.get("labels"),
        "raw_keys": sorted(example.keys()),
    }
    return PubMedQASample(
        sample_id=sample_id,
        question=question,
        context_text=context_text,
        answer=answer,
        long_answer=long_answer,
        metadata=metadata,
    )


def load_or_prepare_dataset(
    hf_id: str,
    subset: str,
    cache_path: str | Path,
    hf_cache_dir: str | Path | None = None,
) -> list[PubMedQASample]:
    cached_rows = read_jsonl(cache_path)
    if cached_rows:
        return [PubMedQASample(**row) for row in cached_rows]

    load_kwargs = {}
    if hf_cache_dir is not None:
        load_kwargs["cache_dir"] = str(hf_cache_dir)
    raw_dataset = load_dataset(hf_id, subset, **load_kwargs)
    if "train" in raw_dataset:
        raw_rows = raw_dataset["train"]
    else:
        split_name = next(iter(raw_dataset.keys()))
        raw_rows = raw_dataset[split_name]

    samples = [_normalize_example(example, index) for index, example in enumerate(raw_rows)]
    samples = [sample for sample in samples if sample.question and sample.context_text]
    ensure_dir(Path(cache_path).parent)
    write_jsonl(cache_path, [sample.to_dict() for sample in samples])
    return samples


def split_samples(
    samples: list[PubMedQASample],
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
) -> dict[str, list[PubMedQASample]]:
    total_requested = train_size + val_size + test_size
    if len(samples) < total_requested:
        raise ValueError(
            f"Requested {total_requested} labeled samples, but only found {len(samples)} usable rows."
        )
    rng = random.Random(seed)
    shuffled = list(samples)
    rng.shuffle(shuffled)
    train_end = train_size
    val_end = train_end + val_size
    test_end = val_end + test_size
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:test_end],
    }
