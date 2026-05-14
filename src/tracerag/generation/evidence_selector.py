from __future__ import annotations

import re

from tracerag.retrieval.bm25 import tokenize


SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


def _jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


def split_sentences(text: str) -> list[str]:
    sentences = [sentence.strip() for sentence in SENTENCE_SPLIT_PATTERN.split(text) if sentence.strip()]
    return sentences if sentences else [text.strip()]


def select_support_sentences(
    question: str,
    retrievals: list[dict],
    max_sentences: int = 6,
    max_sentences_per_doc: int = 2,
    min_score: float = 0.12,
) -> list[dict]:
    query_tokens = set(tokenize(question))
    candidates: list[tuple[float, int, int, str, str]] = []
    for doc_rank, item in enumerate(retrievals, start=1):
        sentences = split_sentences(item["text"])
        for sent_idx, sentence in enumerate(sentences):
            sent_tokens = set(tokenize(sentence))
            overlap = _jaccard(query_tokens, sent_tokens)
            if overlap <= 0.0:
                continue
            candidates.append((overlap, doc_rank, sent_idx, item["doc_id"], sentence))

    candidates.sort(key=lambda row: (row[0], -row[1]), reverse=True)
    selected: list[dict] = []
    per_doc_counts: dict[str, int] = {}
    for score, doc_rank, sent_idx, doc_id, sentence in candidates:
        if len(selected) >= max_sentences:
            break
        if score < min_score:
            continue
        if per_doc_counts.get(doc_id, 0) >= max_sentences_per_doc:
            continue
        per_doc_counts[doc_id] = per_doc_counts.get(doc_id, 0) + 1
        selected.append(
            {
                "doc_id": doc_id,
                "sentence": sentence,
                "score": float(score),
                "doc_rank": doc_rank,
                "sentence_rank": sent_idx + 1,
            }
        )
    return selected or [
        {
            "doc_id": retrievals[0]["doc_id"],
            "sentence": split_sentences(retrievals[0]["text"])[0],
            "score": 0.0,
            "doc_rank": 1,
            "sentence_rank": 1,
        }
    ]


def select_support_passages(
    question: str,
    retrievals: list[dict],
    max_passages: int = 4,
    max_passages_per_doc: int = 2,
    min_score: float = 0.12,
) -> list[dict]:
    query_tokens = set(tokenize(question))
    candidates: list[tuple[float, int, int, str, str]] = []
    sentence_cache: dict[str, list[str]] = {}
    for doc_rank, item in enumerate(retrievals, start=1):
        sentences = split_sentences(item["text"])
        sentence_cache[item["doc_id"]] = sentences
        for sent_idx, sentence in enumerate(sentences):
            sent_tokens = set(tokenize(sentence))
            overlap = _jaccard(query_tokens, sent_tokens)
            if overlap <= 0.0:
                continue
            candidates.append((overlap, doc_rank, sent_idx, item["doc_id"], sentence))

    candidates.sort(key=lambda row: (row[0], -row[1]), reverse=True)
    selected: list[dict] = []
    per_doc_counts: dict[str, int] = {}
    used_spans: set[tuple[str, int]] = set()
    for score, doc_rank, sent_idx, doc_id, sentence in candidates:
        if len(selected) >= max_passages:
            break
        if score < min_score:
            continue
        if per_doc_counts.get(doc_id, 0) >= max_passages_per_doc:
            continue
        if (doc_id, sent_idx) in used_spans:
            continue
        sentences = sentence_cache[doc_id]
        start = max(0, sent_idx - 1)
        end = min(len(sentences), sent_idx + 2)
        passage = " ".join(sentences[start:end]).strip()
        per_doc_counts[doc_id] = per_doc_counts.get(doc_id, 0) + 1
        used_spans.add((doc_id, sent_idx))
        selected.append(
            {
                "doc_id": doc_id,
                "sentence": passage,
                "score": float(score),
                "doc_rank": doc_rank,
                "sentence_rank": sent_idx + 1,
            }
        )
    return selected or [
        {
            "doc_id": retrievals[0]["doc_id"],
            "sentence": split_sentences(retrievals[0]["text"])[0],
            "score": 0.0,
            "doc_rank": 1,
            "sentence_rank": 1,
        }
    ]
