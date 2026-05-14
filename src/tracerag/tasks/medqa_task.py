from __future__ import annotations

from dataclasses import dataclass

from tracerag.data.medqa import MedQASample, load_or_prepare_medqa_dataset, split_medqa_samples
from tracerag.retrieval.bm25 import Document


def build_medqa_prompt(question: str, options: list[str], evidence: list[dict], max_doc_chars: int) -> str:
    evidence_text = "\n".join(
        f"[{idx}] {(item.get('sentence') or item.get('text') or '')[:max_doc_chars].strip().replace(chr(10), ' ')}"
        for idx, item in enumerate(evidence, start=1)
    )
    options_text = "\n".join(f"{chr(65 + idx)}. {option}" for idx, option in enumerate(options))
    return (
        "You are a medical multiple-choice reasoning assistant.\n"
        "Use the evidence to choose exactly one option.\n"
        "Output only the final option letter: A, B, C, or D.\n\n"
        f"Question: {question}\n\n"
        f"Options:\n{options_text}\n\n"
        f"Evidence:\n{evidence_text}\n\n"
        "Answer:"
    )


@dataclass
class MedQATaskAdapter:
    hf_id: str
    subset: str
    cache_path: str
    hf_cache_dir: str | None
    local_medqa_root: str | None = None

    def load_samples(self) -> list[MedQASample]:
        return load_or_prepare_medqa_dataset(
            hf_id=self.hf_id,
            subset=self.subset,
            cache_path=self.cache_path,
            hf_cache_dir=self.hf_cache_dir,
            local_medqa_root=self.local_medqa_root,
        )

    @staticmethod
    def split(samples: list[MedQASample], train_size: int, val_size: int, test_size: int, seed: int):
        return split_medqa_samples(samples, train_size, val_size, test_size, seed)

    @staticmethod
    def sample_to_document(sample: MedQASample, min_doc_chars: int) -> Document:
        option_lines = " ".join(f"{chr(65 + idx)}. {option}" for idx, option in enumerate(sample.options))
        text = f"{sample.question} {option_lines}".strip()
        return Document(doc_id=sample.sample_id, text=text, source_type="medqa_question")

    @staticmethod
    def build_prompt(sample: MedQASample, evidence: list[dict], max_doc_chars: int) -> str:
        return build_medqa_prompt(sample.question, sample.options, evidence, max_doc_chars)

    @staticmethod
    def gold_answer(sample: MedQASample) -> str:
        return chr(65 + sample.answer_idx).lower()

    @staticmethod
    def answer_choices() -> list[str]:
        return ["a", "b", "c", "d"]
