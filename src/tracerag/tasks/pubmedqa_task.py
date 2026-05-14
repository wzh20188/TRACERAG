from __future__ import annotations

from dataclasses import dataclass

from tracerag.data.pubmedqa import PubMedQASample, load_or_prepare_dataset, split_samples
from tracerag.generation.hf_generator import build_pubmedqa_prompt
from tracerag.retrieval.bm25 import Document


@dataclass
class PubMedQATaskAdapter:
    hf_id: str
    subset: str
    cache_path: str
    hf_cache_dir: str | None

    def load_samples(self) -> list[PubMedQASample]:
        return load_or_prepare_dataset(
            hf_id=self.hf_id,
            subset=self.subset,
            cache_path=self.cache_path,
            hf_cache_dir=self.hf_cache_dir,
        )

    @staticmethod
    def split(samples: list[PubMedQASample], train_size: int, val_size: int, test_size: int, seed: int):
        return split_samples(samples, train_size, val_size, test_size, seed)

    @staticmethod
    def sample_to_document(sample: PubMedQASample, min_doc_chars: int) -> Document:
        text = sample.context_text.strip()
        if len(text) < min_doc_chars and sample.long_answer:
            text = f"{text} {sample.long_answer}".strip()
        return Document(doc_id=sample.sample_id, text=text)

    @staticmethod
    def build_prompt(sample: PubMedQASample, evidence: list[dict], max_doc_chars: int) -> str:
        return build_pubmedqa_prompt(sample.question, evidence, max_doc_chars)

    @staticmethod
    def gold_answer(sample: PubMedQASample) -> str:
        return sample.answer

    @staticmethod
    def answer_choices() -> list[str]:
        return ["yes", "no", "maybe"]
