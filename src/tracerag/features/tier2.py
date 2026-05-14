from __future__ import annotations

import re
from statistics import mean

from tracerag.retrieval.bm25 import tokenize


NEGATION_TOKENS = {"no", "not", "without", "absence", "absent", "neither", "never"}
HEDGE_TOKENS = {"may", "might", "could", "possible", "possibly", "suggest", "suggests", "unclear", "inconclusive"}
FACET_HINTS = {
    "population": {"patients", "infants", "women", "men", "subjects", "children"},
    "intervention": {"treatment", "therapy", "surgery", "imaging", "drug", "procedure"},
    "outcome": {"improve", "improved", "associated", "increase", "decrease", "detection", "risk"},
}


def _contains_negation(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered.split() for token in NEGATION_TOKENS)


def _contains_hedge(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered.split() for token in HEDGE_TOKENS)


def _facet_coverage(question: str, retrievals: list[dict]) -> float:
    question_tokens = set(tokenize(question))
    evidence_text = " ".join(item["text"].lower() for item in retrievals)
    present = 0
    for hint_tokens in FACET_HINTS.values():
        if question_tokens & hint_tokens and any(token in evidence_text for token in hint_tokens):
            present += 1
    if present == 0 and not question_tokens:
        return 0.0
    return present / max(len(FACET_HINTS), 1)


def extract_tier2_features(question: str, retrievals: list[dict]) -> dict[str, float]:
    if not retrievals:
        return {
            "contradiction_ratio": 0.0,
            "negation_consistency": 0.0,
            "hedge_ratio": 0.0,
            "facet_coverage": 0.0,
        }

    neg_flags = [_contains_negation(item["text"]) for item in retrievals]
    hedge_flags = [_contains_hedge(item["text"]) for item in retrievals]

    contradictory_pairs = 0
    total_pairs = 0
    for left in range(len(neg_flags)):
        for right in range(left + 1, len(neg_flags)):
            total_pairs += 1
            if neg_flags[left] != neg_flags[right]:
                contradictory_pairs += 1

    contradiction_ratio = contradictory_pairs / total_pairs if total_pairs else 0.0
    majority_neg = mean(1.0 if flag else 0.0 for flag in neg_flags) >= 0.5
    consistent = sum(1 for flag in neg_flags if flag == majority_neg) / max(len(neg_flags), 1)

    return {
        "contradiction_ratio": float(contradiction_ratio),
        "negation_consistency": float(consistent),
        "hedge_ratio": float(mean(1.0 if flag else 0.0 for flag in hedge_flags)),
        "facet_coverage": float(_facet_coverage(question, retrievals)),
    }
