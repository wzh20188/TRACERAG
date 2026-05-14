from __future__ import annotations

from statistics import mean

from tracerag.retrieval.bm25 import tokenize


NEGATION_TOKENS = {"no", "not", "without", "absence", "absent", "neither", "never"}
HEDGE_TOKENS = {"may", "might", "could", "possible", "possibly", "suggest", "suggests", "unclear", "inconclusive"}


def _jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


def _contains_negation(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered.split() for token in NEGATION_TOKENS)


def _contains_hedge(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered.split() for token in HEDGE_TOKENS)


def extract_disagreement_features(
    question: str,
    generation_retrievals: list[dict],
    risk_retrievals: list[dict],
) -> dict[str, float]:
    if not generation_retrievals or not risk_retrievals:
        return {
            "gen_risk_top1_jaccard": 0.0,
            "gen_risk_mean_cross_jaccard": 0.0,
            "gen_risk_query_overlap_gap": 0.0,
            "gen_risk_union_jaccard": 0.0,
            "gen_risk_negation_gap": 0.0,
            "gen_risk_hedge_gap": 0.0,
        }

    query_tokens = set(tokenize(question))
    gen_sets = [set(tokenize(item["text"])) for item in generation_retrievals]
    risk_sets = [set(tokenize(item["text"])) for item in risk_retrievals]

    gen_query_overlap = mean(_jaccard(query_tokens, token_set) for token_set in gen_sets)
    risk_query_overlap = mean(_jaccard(query_tokens, token_set) for token_set in risk_sets)

    cross_scores = []
    for gen_set in gen_sets[:3]:
        for risk_set in risk_sets[:3]:
            cross_scores.append(_jaccard(gen_set, risk_set))

    gen_union = set().union(*gen_sets)
    risk_union = set().union(*risk_sets)

    gen_neg_rate = mean(1.0 if _contains_negation(item["text"]) else 0.0 for item in generation_retrievals)
    risk_neg_rate = mean(1.0 if _contains_negation(item["text"]) else 0.0 for item in risk_retrievals)
    gen_hedge_rate = mean(1.0 if _contains_hedge(item["text"]) else 0.0 for item in generation_retrievals)
    risk_hedge_rate = mean(1.0 if _contains_hedge(item["text"]) else 0.0 for item in risk_retrievals)

    return {
        "gen_risk_top1_jaccard": float(_jaccard(gen_sets[0], risk_sets[0])),
        "gen_risk_mean_cross_jaccard": float(mean(cross_scores) if cross_scores else 0.0),
        "gen_risk_query_overlap_gap": float(abs(gen_query_overlap - risk_query_overlap)),
        "gen_risk_union_jaccard": float(_jaccard(gen_union, risk_union)),
        "gen_risk_negation_gap": float(abs(gen_neg_rate - risk_neg_rate)),
        "gen_risk_hedge_gap": float(abs(gen_hedge_rate - risk_hedge_rate)),
    }
