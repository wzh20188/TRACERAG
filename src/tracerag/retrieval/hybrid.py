from __future__ import annotations

from collections import defaultdict

from tracerag.retrieval.bm25 import tokenize

STOPWORD_LIKE_TOKENS = {
    "is",
    "are",
    "was",
    "were",
    "be",
    "do",
    "does",
    "did",
    "can",
    "could",
    "should",
    "would",
    "may",
    "might",
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "to",
    "for",
    "with",
    "and",
    "or",
    "as",
    "by",
    "from",
    "at",
    "after",
    "before",
    "role",
    "study",
    "treatment",
    "patients",
    "improve",
    "improved",
    "increase",
    "increased",
    "decrease",
    "decreased",
    "associated",
    "expression",
}


def extract_content_query_tokens(query: str) -> set[str]:
    query_tokens = set(tokenize(query))
    return {token for token in query_tokens if len(token) >= 5 and token not in STOPWORD_LIKE_TOKENS}


def filter_by_content_tokens(query: str, retrievals: list[dict]) -> list[dict]:
    content_tokens = extract_content_query_tokens(query)
    if not content_tokens:
        return retrievals
    filtered = []
    for item in retrievals:
        doc_tokens = set(tokenize(item["text"]))
        if content_tokens & doc_tokens:
            filtered.append(item)
    return filtered or retrievals


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    top_k: int,
    k: int = 60,
) -> list[dict]:
    fused_scores: dict[str, float] = defaultdict(float)
    payloads: dict[str, dict] = {}
    for ranked in ranked_lists:
        for item in ranked:
            doc_id = item["doc_id"]
            fused_scores[doc_id] += 1.0 / (k + item["rank"])
            if doc_id not in payloads:
                payloads[doc_id] = dict(item)

    sorted_doc_ids = sorted(fused_scores, key=lambda doc_id: fused_scores[doc_id], reverse=True)
    results: list[dict] = []
    for rank, doc_id in enumerate(sorted_doc_ids[:top_k], start=1):
        base = dict(payloads[doc_id])
        base["score"] = float(fused_scores[doc_id])
        base["rank"] = rank
        results.append(base)
    return results


def rerank_by_query_overlap(query: str, retrievals: list[dict], top_k: int) -> list[dict]:
    query_tokens = set(tokenize(query))
    content_tokens = extract_content_query_tokens(query)
    rescored = []
    for item in retrievals:
        doc_tokens = set(tokenize(item["text"]))
        full_overlap = len(query_tokens & doc_tokens) / max(len(query_tokens), 1)
        content_overlap = len(content_tokens & doc_tokens) / max(len(content_tokens), 1) if content_tokens else 0.0
        rerank_score = float(item["score"]) + (0.25 * full_overlap) + (2.0 * content_overlap)
        updated = dict(item)
        updated["score"] = rerank_score
        rescored.append(updated)
    rescored.sort(key=lambda row: row["score"], reverse=True)
    for rank, item in enumerate(rescored[:top_k], start=1):
        item["rank"] = rank
    return rescored[:top_k]
