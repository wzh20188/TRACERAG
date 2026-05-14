from __future__ import annotations

import math
from statistics import mean, pstdev

from tracerag.retrieval.bm25 import tokenize


def _safe_mean(values: list[float]) -> float:
    return mean(values) if values else 0.0


def _safe_std(values: list[float]) -> float:
    return pstdev(values) if len(values) > 1 else 0.0


def _jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


def extract_tier1_features(question: str, retrievals: list[dict]) -> dict[str, float]:
    query_tokens = tokenize(question)
    query_set = set(query_tokens)
    scores = [float(item["score"]) for item in retrievals]
    doc_token_sets = [set(tokenize(item["text"])) for item in retrievals]
    doc_lengths = [len(tokenize(item["text"])) for item in retrievals]
    overlaps = []
    for token_set in doc_token_sets:
        overlaps.append(_jaccard(query_set, token_set))
    pairwise_agreement = []
    for left in range(len(doc_token_sets)):
        for right in range(left + 1, len(doc_token_sets)):
            pairwise_agreement.append(_jaccard(doc_token_sets[left], doc_token_sets[right]))
    source_types = [item.get("source_type", "unknown") for item in retrievals]
    source_type_counts = {}
    for source_type in source_types:
        source_type_counts[source_type] = source_type_counts.get(source_type, 0) + 1
    total_sources = max(len(source_types), 1)
    source_entropy = 0.0
    for count in source_type_counts.values():
        probability = count / total_sources
        source_entropy -= probability * math.log(probability + 1e-12)

    top_score = scores[0] if scores else 0.0
    second_score = scores[1] if len(scores) > 1 else 0.0
    union_doc_tokens = set().union(*doc_token_sets) if doc_token_sets else set()
    union_overlap = _jaccard(query_set, union_doc_tokens)
    return {
        "question_length_tokens": float(len(query_tokens)),
        "topk_docs": float(len(retrievals)),
        "score_max": float(top_score),
        "score_mean": float(_safe_mean(scores)),
        "score_std": float(_safe_std(scores)),
        "score_min": float(min(scores) if scores else 0.0),
        "score_gap_1_2": float(top_score - second_score),
        "score_gap_1_mean": float(top_score - _safe_mean(scores)),
        "query_overlap_max": float(max(overlaps) if overlaps else 0.0),
        "query_overlap_mean": float(_safe_mean(overlaps)),
        "query_overlap_union": float(union_overlap),
        "evidence_agreement_mean": float(_safe_mean(pairwise_agreement)),
        "doc_length_mean": float(_safe_mean(doc_lengths)),
        "doc_length_std": float(_safe_std(doc_lengths)),
        "source_type_count": float(len(source_type_counts)),
        "source_type_entropy": float(source_entropy),
    }
