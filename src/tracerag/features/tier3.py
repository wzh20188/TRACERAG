from __future__ import annotations

from statistics import mean

from tracerag.generation.hf_generator import HuggingFaceGenerator


SUFFICIENCY_LABELS = ["insufficient", "partial", "sufficient"]
QUALITY_LABELS = ["low", "medium", "high"]


def build_sufficiency_prompt(question: str, retrievals: list[dict]) -> str:
    evidence = "\n".join(f"[{idx}] {item['text'][:500]}" for idx, item in enumerate(retrievals, start=1))
    return (
        "You are judging whether the evidence below is sufficient to answer the medical question.\n"
        "Return one label only: insufficient, partial, or sufficient.\n\n"
        f"Question: {question}\n\n"
        f"Evidence:\n{evidence}\n\n"
        "Label:"
    )


def build_quality_prompt(question: str, retrievals: list[dict]) -> str:
    evidence = "\n".join(f"[{idx}] {item['text'][:500]}" for idx, item in enumerate(retrievals, start=1))
    return (
        "You are judging the overall evidence quality for a medical QA task.\n"
        "Return one label only: low, medium, or high.\n\n"
        f"Question: {question}\n\n"
        f"Evidence:\n{evidence}\n\n"
        "Label:"
    )


def _label_to_score(label: str, labels: list[str]) -> float:
    if label not in labels:
        return 0.0
    if len(labels) == 1:
        return 1.0
    return labels.index(label) / (len(labels) - 1)


def extract_tier3_features(
    generator: HuggingFaceGenerator,
    question: str,
    retrievals: list[dict],
) -> dict[str, float]:
    sufficiency = generator.classify_choices(
        prompt=build_sufficiency_prompt(question, retrievals),
        choices=SUFFICIENCY_LABELS,
    )
    quality = generator.classify_choices(
        prompt=build_quality_prompt(question, retrievals),
        choices=QUALITY_LABELS,
    )
    return {
        "tier3_sufficiency_score": float(_label_to_score(sufficiency.answer, SUFFICIENCY_LABELS)),
        "tier3_quality_score": float(_label_to_score(quality.answer, QUALITY_LABELS)),
        "tier3_margin": float(
            max(sufficiency.candidate_scores.values()) - min(sufficiency.candidate_scores.values())
            if sufficiency.candidate_scores
            else 0.0
        ),
        "tier3_mean_confidence": float(
            mean(
                [
                    max(sufficiency.candidate_scores.values()) if sufficiency.candidate_scores else 0.0,
                    max(quality.candidate_scores.values()) if quality.candidate_scores else 0.0,
                ]
            )
        ),
    }
