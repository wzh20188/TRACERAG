from __future__ import annotations

import random
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset

from tracerag.utils.io import read_jsonl, write_jsonl


@dataclass
class MedQASample:
    sample_id: str
    question: str
    options: list[str]
    answer_idx: int
    answer_text: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return " ".join(_flatten_text(item) for item in value if _flatten_text(item))
    if isinstance(value, dict):
        if "text" in value:
            return _flatten_text(value["text"])
        return " ".join(_flatten_text(item) for item in value.values() if _flatten_text(item))
    return str(value).strip()


def _normalize_choices(example: dict[str, Any]) -> tuple[list[str], int, str]:
    raw_choices = example.get("choices") or example.get("options") or example.get("answer_choices")
    raw_answer = example.get("answer") or example.get("label") or example.get("target")
    if isinstance(raw_choices, dict):
        if "text" in raw_choices:
            texts = [_flatten_text(item) for item in raw_choices["text"]]
            labels = raw_choices.get("label") or raw_choices.get("labels")
        else:
            labels = list(raw_choices.keys())
            texts = [_flatten_text(raw_choices[label]) for label in labels]
    elif isinstance(raw_choices, list):
        texts = []
        labels = []
        for idx, item in enumerate(raw_choices):
            if isinstance(item, dict):
                labels.append(str(item.get("label") or item.get("key") or chr(65 + idx)))
                texts.append(_flatten_text(item.get("text") or item.get("value") or item))
            else:
                labels.append(chr(65 + idx))
                texts.append(_flatten_text(item))
    else:
        texts = []
        labels = []
        for key in ("opa", "opb", "opc", "opd", "option_a", "option_b", "option_c", "option_d"):
            if key in example:
                labels.append(chr(65 + len(labels)))
                texts.append(_flatten_text(example[key]))
    if not texts:
        raise ValueError("Could not parse MedQA choices from example.")

    answer_idx = 0
    answer_text = texts[0]
    if isinstance(raw_answer, int):
        answer_idx = raw_answer
        answer_text = texts[answer_idx]
    else:
        answer_str = str(raw_answer).strip()
        upper = answer_str.upper()
        if upper in labels:
            answer_idx = labels.index(upper)
            answer_text = texts[answer_idx]
        else:
            for idx, option in enumerate(texts):
                if answer_str and answer_str.lower() == option.lower():
                    answer_idx = idx
                    answer_text = option
                    break
    return texts, answer_idx, answer_text


def _normalize_example(example: dict[str, Any], index: int) -> MedQASample:
    question = _flatten_text(example.get("question") or example.get("query"))
    options, answer_idx, answer_text = _normalize_choices(example)
    sample_id = str(example.get("id") or example.get("qid") or f"medqa-{index}")
    metadata = {
        "raw_keys": sorted(example.keys()),
        "source": example.get("source"),
        "subject_name": example.get("subject_name"),
    }
    return MedQASample(
        sample_id=sample_id,
        question=question,
        options=options,
        answer_idx=answer_idx,
        answer_text=answer_text,
        metadata=metadata,
    )


def load_or_prepare_medqa_dataset(
    hf_id: str,
    subset: str,
    cache_path: str | Path,
    hf_cache_dir: str | Path | None = None,
    local_medqa_root: str | Path | None = None,
) -> list[MedQASample]:
    cached_rows = read_jsonl(cache_path)
    if cached_rows:
        return [MedQASample(**row) for row in cached_rows]

    if local_medqa_root is not None:
        root = Path(local_medqa_root)
        if subset == "med_qa_en_4options_bigbio_qa":
            paths = [
                root / "data_clean" / "questions" / "US" / "4_options" / "phrases_no_exclude_train.jsonl",
                root / "data_clean" / "questions" / "US" / "4_options" / "phrases_no_exclude_dev.jsonl",
                root / "data_clean" / "questions" / "US" / "4_options" / "phrases_no_exclude_test.jsonl",
            ]
        else:
            paths = [
                root / "data_clean" / "questions" / "US" / "train.jsonl",
                root / "data_clean" / "questions" / "US" / "dev.jsonl",
                root / "data_clean" / "questions" / "US" / "test.jsonl",
            ]
        samples = []
        for path in paths:
            with path.open("r", encoding="utf-8") as fin:
                for index, line in enumerate(fin):
                    if not line.strip():
                        continue
                    example = json.loads(line)
                    samples.append(_normalize_example(example, len(samples)))
        samples = [sample for sample in samples if sample.question and sample.options]
        write_jsonl(cache_path, [sample.to_dict() for sample in samples])
        return samples

    load_kwargs = {}
    if hf_cache_dir is not None:
        load_kwargs["cache_dir"] = str(hf_cache_dir)
    dataset = load_dataset(hf_id, subset, **load_kwargs)
    if "train" in dataset:
        rows = dataset["train"]
    else:
        split_name = next(iter(dataset.keys()))
        rows = dataset[split_name]

    samples = [_normalize_example(example, index) for index, example in enumerate(rows)]
    samples = [sample for sample in samples if sample.question and sample.options]
    write_jsonl(cache_path, [sample.to_dict() for sample in samples])
    return samples


def split_medqa_samples(
    samples: list[MedQASample],
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
) -> dict[str, list[MedQASample]]:
    total_requested = train_size + val_size + test_size
    if len(samples) < total_requested:
        raise ValueError(f"Requested {total_requested} MedQA samples, but only found {len(samples)}.")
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
