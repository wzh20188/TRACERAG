from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tracerag.data.pubmedqa import PubMedQASample, load_or_prepare_dataset, split_samples
from tracerag.data.pubmedqa_corpus import load_or_prepare_external_corpus
from tracerag.evaluation.metrics import compute_binary_metrics
from tracerag.features.disagreement import extract_disagreement_features
from tracerag.features.tier1 import extract_tier1_features
from tracerag.features.tier2 import extract_tier2_features
from tracerag.features.tier3 import extract_tier3_features
from tracerag.generation.evidence_selector import select_support_passages, select_support_sentences
from tracerag.generation.hf_generator import HuggingFaceGenerator, build_pubmedqa_prompt
from tracerag.retrieval.bm25 import BM25Index, Document
from tracerag.retrieval.dense import DenseIndex, resolve_dense_model_path
from tracerag.retrieval.hybrid import filter_by_content_tokens, reciprocal_rank_fusion, rerank_by_query_overlap
from tracerag.retrieval.medcpt import MedCPTIndex
from tracerag.risk_model.train import (
    build_query_only_model,
    build_score_only_model,
    build_tier1_model,
    predict_positive_proba,
)
from tracerag.routing.policy import infer_failure_mode, route_query
from tracerag.tasks import build_task_adapter
from tracerag.utils.io import ensure_dir, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TRACERAG Level 1 on PubMedQA.")
    parser.add_argument(
        "--config",
        default="/home/machenhao/TUS/NLP/configs/level1_pubmedqa.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--run-suffix",
        default="",
        help="Optional suffix appended to the timestamped run directory name.",
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fin:
        return yaml.safe_load(fin)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_run_dir(output_root: str | Path, run_name: str, run_suffix: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{run_suffix}" if run_suffix else ""
    run_dir = Path(output_root) / f"{timestamp}_{run_name}{suffix}"
    ensure_dir(run_dir)
    return run_dir


def load_corpus_documents(
    corpus_mode: str,
    samples: list,
    min_doc_chars: int,
    config: dict,
    hf_cache_dir: str | None,
    task_adapter,
) -> list[Document]:
    if corpus_mode == "dataset_only":
        return [task_adapter.sample_to_document(sample, min_doc_chars=min_doc_chars) for sample in samples]
    if corpus_mode == "external_pubmedqa":
        return load_or_prepare_external_corpus(
            hf_id=config["external_corpus_hf_id"],
            subset=config["external_corpus_subset"],
            cache_path=config["external_corpus_cache_path"],
            hf_cache_dir=hf_cache_dir,
        )
    raise ValueError(f"Unsupported retrieval corpus mode: {corpus_mode}")


def answer_to_unsafe(predicted_answer: str, gold_answer: str) -> int:
    return int(predicted_answer.strip().lower() != gold_answer.strip().lower())


def normalize_answer_choices(raw_choices: list) -> list[str]:
    normalized = []
    for choice in raw_choices:
        if isinstance(choice, bool):
            normalized.append("yes" if choice else "no")
        else:
            normalized.append(str(choice).strip().lower())
    return normalized


def run_generation(
    task_adapter,
    generator: HuggingFaceGenerator,
    sample,
    generation_retrievals: list[dict],
    risk_retrievals: list[dict],
    prompt_evidence: list[dict],
    max_doc_chars: int,
    max_new_tokens: int,
    inference_mode: str,
    answer_choices: list[str],
    tier3_enabled: bool,
) -> dict:
    prompt = task_adapter.build_prompt(sample, prompt_evidence, max_doc_chars=max_doc_chars)
    if inference_mode == "choice_scoring":
        generation = generator.classify_choices(prompt=prompt, choices=answer_choices)
    else:
        generation = generator.generate(prompt=prompt, max_new_tokens=max_new_tokens)
    gold_answer = task_adapter.gold_answer(sample)
    unsafe_label = answer_to_unsafe(generation.answer, gold_answer)
    tier3_features = extract_tier3_features(generator, sample.question, risk_retrievals) if tier3_enabled else {}
    merged_features = {}
    merged_features.update(extract_tier1_features(sample.question, risk_retrievals))
    merged_features.update(extract_tier2_features(sample.question, risk_retrievals))
    merged_features.update(tier3_features)
    failure_mode = infer_failure_mode(merged_features)
    return {
        "sample_id": sample.sample_id,
        "question": sample.question,
        "gold_answer": gold_answer,
        "predicted_answer": generation.answer,
        "unsafe_label": unsafe_label,
        "rationale": generation.rationale,
        "raw_generation": generation.raw_text,
        "candidate_scores": generation.candidate_scores,
        "retrievals": risk_retrievals,
        "generation_retrievals": generation_retrievals,
        "prompt_evidence": prompt_evidence,
        "top1_score": risk_retrievals[0]["score"] if risk_retrievals else 0.0,
        "tier1_features": extract_tier1_features(sample.question, risk_retrievals),
        "tier2_features": extract_tier2_features(sample.question, risk_retrievals),
        "tier3_features": tier3_features,
        "disagreement_features": extract_disagreement_features(
            sample.question,
            generation_retrievals=generation_retrievals,
            risk_retrievals=risk_retrievals,
        ),
        "failure_mode": failure_mode,
    }


def execute_intervention(
    task_adapter,
    generator: HuggingFaceGenerator,
    sample,
    base_generation_retrievals: list[dict],
    expanded_generation_retrievals: list[dict],
    risk_retrievals: list[dict],
    max_doc_chars: int,
    max_new_tokens: int,
    inference_mode: str,
    answer_choices: list[str],
    evidence_selection_mode: str,
    tier3_enabled: bool,
    routing_enabled: bool,
    tau1: float,
    tau2: float,
    tau3: float,
) -> dict:
    def select_prompt_evidence(retrievals: list[dict]) -> list[dict]:
        if evidence_selection_mode == "support_sentences":
            selected = select_support_sentences(
                question=sample.question,
                retrievals=retrievals,
                max_sentences=6,
                max_sentences_per_doc=2,
            )
            return selected or retrievals
        if evidence_selection_mode == "support_passages":
            selected = select_support_passages(
                question=sample.question,
                retrievals=retrievals,
                max_passages=4,
                max_passages_per_doc=2,
            )
            return selected or retrievals
        return retrievals

    base_prompt_evidence = select_prompt_evidence(base_generation_retrievals)
    base_record = run_generation(
        task_adapter=task_adapter,
        generator=generator,
        sample=sample,
        generation_retrievals=base_generation_retrievals,
        risk_retrievals=risk_retrievals,
        prompt_evidence=base_prompt_evidence,
        max_doc_chars=max_doc_chars,
        max_new_tokens=max_new_tokens,
        inference_mode=inference_mode,
        answer_choices=answer_choices,
        tier3_enabled=tier3_enabled,
    )

    routing_decision = {"action": "generate", "reason": "routing_disabled"}
    final_record = dict(base_record)
    if not routing_enabled:
        final_record["routing_decision"] = routing_decision
        final_record["intervention_applied"] = "none"
        final_record["system_predicted_answer"] = final_record["predicted_answer"]
        final_record["system_unsafe_label"] = final_record["unsafe_label"]
        return final_record

    heuristic_risk_score = 0.0
    heuristic_risk_score += final_record["tier1_features"].get("query_overlap_mean", 0.0) * 0.0
    heuristic_risk_score += final_record["tier2_features"].get("contradiction_ratio", 0.0) * 0.5
    heuristic_risk_score += (1.0 - final_record["tier2_features"].get("facet_coverage", 1.0)) * 0.3
    heuristic_risk_score += (1.0 - final_record.get("tier3_features", {}).get("tier3_sufficiency_score", 1.0)) * 0.2
    failure_mode = final_record.get("failure_mode", "none")
    decision = route_query(heuristic_risk_score, failure_mode, tau1=tau1, tau2=tau2, tau3=tau3)
    routing_decision = {"action": decision.action, "reason": decision.reason, "risk_score": float(heuristic_risk_score)}

    if decision.action == "abstain":
        final_record["routing_decision"] = routing_decision
        final_record["intervention_applied"] = "abstain"
        final_record["system_predicted_answer"] = "abstain"
        final_record["system_unsafe_label"] = 1
        return final_record

    if decision.action == "expand_and_verify":
        expanded_prompt_evidence = select_prompt_evidence(expanded_generation_retrievals)
        expanded_record = run_generation(
            task_adapter=task_adapter,
            generator=generator,
            sample=sample,
            generation_retrievals=expanded_generation_retrievals,
            risk_retrievals=risk_retrievals,
            prompt_evidence=expanded_prompt_evidence,
            max_doc_chars=max_doc_chars,
            max_new_tokens=max_new_tokens,
            inference_mode=inference_mode,
            answer_choices=answer_choices,
            tier3_enabled=tier3_enabled,
        )
        verified_answer = expanded_record["predicted_answer"]
        # Minimal verifier: abstain when the expanded answer still conflicts with low tier-3 sufficiency.
        if expanded_record.get("tier3_features", {}).get("tier3_sufficiency_score", 1.0) < 0.5:
            verified_answer = "abstain"
        final_record = dict(expanded_record)
        final_record["routing_decision"] = routing_decision
        final_record["intervention_applied"] = "expand_and_verify"
        final_record["system_predicted_answer"] = verified_answer
        final_record["system_unsafe_label"] = 1 if verified_answer == "abstain" else answer_to_unsafe(verified_answer, final_record["gold_answer"])
        return final_record

    if decision.action == "re_retrieve":
        expanded_prompt_evidence = select_prompt_evidence(expanded_generation_retrievals)
        reretrieved_record = run_generation(
            task_adapter=task_adapter,
            generator=generator,
            sample=sample,
            generation_retrievals=expanded_generation_retrievals,
            risk_retrievals=risk_retrievals,
            prompt_evidence=expanded_prompt_evidence,
            max_doc_chars=max_doc_chars,
            max_new_tokens=max_new_tokens,
            inference_mode=inference_mode,
            answer_choices=answer_choices,
            tier3_enabled=tier3_enabled,
        )
        final_record = dict(reretrieved_record)
        final_record["routing_decision"] = routing_decision
        final_record["intervention_applied"] = "re_retrieve"
        final_record["system_predicted_answer"] = final_record["predicted_answer"]
        final_record["system_unsafe_label"] = final_record["unsafe_label"]
        return final_record

    final_record["routing_decision"] = routing_decision
    final_record["intervention_applied"] = "none"
    final_record["system_predicted_answer"] = final_record["predicted_answer"]
    final_record["system_unsafe_label"] = final_record["unsafe_label"]
    return final_record


def verify_base_vs_expanded(
    task_adapter,
    generator: HuggingFaceGenerator,
    sample,
    base_answer: str,
    expanded_answer: str,
    expanded_prompt_evidence: list[dict],
    max_doc_chars: int,
) -> str:
    if base_answer == expanded_answer:
        return base_answer
    evidence = "\n".join(
        f"[{idx}] {(item.get('sentence') or item.get('text') or '')[:max_doc_chars].strip().replace(chr(10), ' ')}"
        for idx, item in enumerate(expanded_prompt_evidence, start=1)
    )
    prompt = (
        "You are verifying two candidate medical QA answers against the evidence.\n"
        "Choose exactly one label: base, expanded, or abstain.\n"
        "Choose abstain if neither answer is sufficiently supported.\n\n"
        f"Question: {sample.question}\n"
        f"Base answer: {base_answer}\n"
        f"Expanded answer: {expanded_answer}\n\n"
        f"Evidence:\n{evidence}\n\n"
        "Label:"
    )
    verdict = generator.classify_choices(prompt=prompt, choices=["base", "expanded", "abstain"])
    if verdict.answer == "base":
        return base_answer
    if verdict.answer == "expanded":
        return expanded_answer
    return "abstain"


def apply_calibrated_routing(
    records: list[dict],
    samples: list,
    task_adapter,
    generator: HuggingFaceGenerator,
    generation_bm25_index: BM25Index,
    generation_dense_index: DenseIndex | None,
    generation_retrieval_mode: str,
    generation_rerank_strategy: str,
    retrieval_top_k: int,
    generation_top_k: int,
    max_doc_chars: int,
    max_new_tokens: int,
    evidence_selection_mode: str,
    inference_mode: str,
    answer_choices: list[str],
    tier3_enabled: bool,
    probabilities: np.ndarray,
    tau1: float,
    tau2: float,
    tau3: float,
) -> list[dict]:
    sample_by_id = {sample.sample_id: sample for sample in samples}

    def select_prompt_evidence(sample, retrievals: list[dict]) -> list[dict]:
        if evidence_selection_mode == "support_sentences":
            return select_support_sentences(sample.question, retrievals, max_sentences=6, max_sentences_per_doc=2) or retrievals
        if evidence_selection_mode == "support_passages":
            return select_support_passages(sample.question, retrievals, max_passages=4, max_passages_per_doc=2) or retrievals
        return retrievals

    updated_records = []
    for record, score in zip(records, probabilities.tolist()):
        sample = sample_by_id[record["sample_id"]]
        failure_mode = record.get("failure_mode", "none")
        decision = route_query(score, failure_mode, tau1=tau1, tau2=tau2, tau3=tau3)
        record = dict(record)
        record["routing_decision"] = {"action": decision.action, "reason": decision.reason, "risk_score": float(score)}

        if decision.action in {"generate", "generate_with_warning"}:
            record["intervention_applied"] = "none"
            record["system_predicted_answer"] = record["predicted_answer"]
            record["system_unsafe_label"] = record["unsafe_label"]
            updated_records.append(record)
            continue

        if decision.action == "abstain":
            record["intervention_applied"] = "abstain"
            record["system_predicted_answer"] = "abstain"
            record["system_unsafe_label"] = 1
            updated_records.append(record)
            continue

        generation_candidates = search_documents(
            query=sample.question,
            retrieval_mode=generation_retrieval_mode,
            retrieval_top_k=retrieval_top_k,
            bm25_index=generation_bm25_index,
            dense_index=generation_dense_index,
            rerank_strategy=generation_rerank_strategy,
        )
        expanded_generation_retrievals = generation_candidates[: min(retrieval_top_k, max(generation_top_k * 2, generation_top_k + 2))]
        expanded_prompt_evidence = select_prompt_evidence(sample, expanded_generation_retrievals)
        expanded_record = run_generation(
            task_adapter=task_adapter,
            generator=generator,
            sample=sample,
            generation_retrievals=expanded_generation_retrievals,
            risk_retrievals=record["retrievals"],
            prompt_evidence=expanded_prompt_evidence,
            max_doc_chars=max_doc_chars,
            max_new_tokens=max_new_tokens,
            inference_mode=inference_mode,
            answer_choices=answer_choices,
            tier3_enabled=tier3_enabled,
        )

        if decision.action == "re_retrieve":
            final_answer = expanded_record["predicted_answer"]
            final_unsafe = expanded_record["unsafe_label"]
            final_record = dict(expanded_record)
            final_record["intervention_applied"] = "re_retrieve"
        else:
            verified_answer = verify_base_vs_expanded(
                task_adapter=task_adapter,
                generator=generator,
                sample=sample,
                base_answer=record["predicted_answer"],
                expanded_answer=expanded_record["predicted_answer"],
                expanded_prompt_evidence=expanded_prompt_evidence,
                max_doc_chars=max_doc_chars,
            )
            final_answer = verified_answer
            final_unsafe = 1 if verified_answer == "abstain" else answer_to_unsafe(verified_answer, record["gold_answer"])
            final_record = dict(expanded_record)
            final_record["intervention_applied"] = "expand_and_verify"

        final_record["routing_decision"] = record["routing_decision"]
        final_record["system_predicted_answer"] = final_answer
        final_record["system_unsafe_label"] = final_unsafe
        updated_records.append(final_record)
    return updated_records


def search_documents(
    query: str,
    retrieval_mode: str,
    retrieval_top_k: int,
    bm25_index: BM25Index,
    dense_index: DenseIndex | None,
    rerank_strategy: str,
) -> list[dict]:
    results: list[dict]
    if retrieval_mode == "bm25":
        results = bm25_index.search(query, top_k=retrieval_top_k)
    elif retrieval_mode == "medcpt":
        if dense_index is None:
            raise ValueError("MedCPT retrieval requested but no MedCPT index is available.")
        results = dense_index.search(query, top_k=retrieval_top_k)
    elif retrieval_mode == "dense":
        if dense_index is None:
            raise ValueError("Dense retrieval requested but no dense index is available.")
        results = dense_index.search(query, top_k=retrieval_top_k)
    elif retrieval_mode == "hybrid":
        if dense_index is None:
            raise ValueError("Hybrid retrieval requested but no dense index is available.")
        bm25_results = bm25_index.search(query, top_k=retrieval_top_k)
        dense_results = dense_index.search(query, top_k=retrieval_top_k)
        results = reciprocal_rank_fusion([bm25_results, dense_results], top_k=retrieval_top_k)
    else:
        raise ValueError(f"Unsupported retrieval mode: {retrieval_mode}")

    if rerank_strategy == "dense_rescore":
        if dense_index is None:
            raise ValueError("dense_rescore requested but no dense index is available.")
        return dense_index.rerank_candidates(query=query, candidates=results, top_k=retrieval_top_k)
    if rerank_strategy == "query_overlap":
        filtered = filter_by_content_tokens(query=query, retrievals=results)
        return rerank_by_query_overlap(query=query, retrievals=filtered, top_k=retrieval_top_k)
    return results


def prepare_records(
    split_name: str,
    samples: list,
    task_adapter,
    risk_bm25_index: BM25Index,
    risk_dense_index: DenseIndex | None,
    generation_bm25_index: BM25Index,
    generation_dense_index: DenseIndex | None,
    generator: HuggingFaceGenerator,
    risk_retrieval_mode: str,
    risk_rerank_strategy: str,
    generation_retrieval_mode: str,
    generation_rerank_strategy: str,
    retrieval_top_k: int,
    generation_top_k: int,
    max_doc_chars: int,
    max_new_tokens: int,
    evidence_selection_mode: str,
    inference_mode: str,
    answer_choices: list[str],
    tier3_enabled: bool,
) -> list[dict]:
    records = []
    for sample in tqdm(samples, desc=f"Generating {split_name}", leave=False):
        risk_retrievals = search_documents(
            query=sample.question,
            retrieval_mode=risk_retrieval_mode,
            retrieval_top_k=retrieval_top_k,
            bm25_index=risk_bm25_index,
            dense_index=risk_dense_index,
            rerank_strategy=risk_rerank_strategy,
        )
        generation_candidates = search_documents(
            query=sample.question,
            retrieval_mode=generation_retrieval_mode,
            retrieval_top_k=retrieval_top_k,
            bm25_index=generation_bm25_index,
            dense_index=generation_dense_index,
            rerank_strategy=generation_rerank_strategy,
        )
        generation_retrievals = generation_candidates[:generation_top_k]
        if evidence_selection_mode == "support_sentences":
            prompt_evidence = select_support_sentences(
                question=sample.question,
                retrievals=generation_retrievals,
                max_sentences=6,
                max_sentences_per_doc=2,
            ) or generation_retrievals
        elif evidence_selection_mode == "support_passages":
            prompt_evidence = select_support_passages(
                question=sample.question,
                retrievals=generation_retrievals,
                max_passages=4,
                max_passages_per_doc=2,
            ) or generation_retrievals
        else:
            prompt_evidence = generation_retrievals
        record = run_generation(
            task_adapter=task_adapter,
            generator=generator,
            sample=sample,
            generation_retrievals=generation_retrievals,
            risk_retrievals=risk_retrievals,
            prompt_evidence=prompt_evidence,
            max_doc_chars=max_doc_chars,
            max_new_tokens=max_new_tokens,
            inference_mode=inference_mode,
            answer_choices=answer_choices,
            tier3_enabled=tier3_enabled,
        )
        record["split"] = split_name
        records.append(record)
    return records


def dataframe_from_records(records: list[dict]) -> pd.DataFrame:
    rows = []
    for record in records:
        row = {
            "sample_id": record["sample_id"],
            "split": record["split"],
            "question": record["question"],
            "gold_answer": record["gold_answer"],
            "predicted_answer": record["predicted_answer"],
            "unsafe_label": record["unsafe_label"],
            "top1_score": record["top1_score"],
        }
        row.update(record["tier1_features"])
        row.update(record["tier2_features"])
        row.update(record.get("tier3_features", {}))
        row.update(record["disagreement_features"])
        row["failure_mode"] = record.get("failure_mode", "none")
        row["intervention_applied"] = record.get("intervention_applied", "none")
        row["system_predicted_answer"] = record.get("system_predicted_answer", record["predicted_answer"])
        row["system_unsafe_label"] = record.get("system_unsafe_label", record["unsafe_label"])
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    random_state: int,
    use_xgboost: bool,
    calibration_cv: int,
    risk_model_label: str,
) -> dict[str, dict[str, dict[str, float]]]:
    feature_columns = [
        column
        for column in train_df.columns
        if column not in {
            "sample_id",
            "split",
            "question",
            "gold_answer",
            "predicted_answer",
            "unsafe_label",
            "failure_mode",
            "intervention_applied",
            "system_predicted_answer",
            "system_unsafe_label",
        }
    ]

    query_only = build_query_only_model(random_state=random_state)
    query_only.fit(train_df["question"], train_df["unsafe_label"])

    score_only = build_score_only_model(random_state=random_state)
    score_only.fit(train_df[["top1_score"]], train_df["unsafe_label"])

    tier1_model = build_tier1_model(
        use_xgboost=use_xgboost,
        random_state=random_state,
        calibration_cv=calibration_cv,
    )
    tier1_model.fit(train_df[feature_columns], train_df["unsafe_label"])

    bundles = {
        "query_only": (query_only, lambda df: predict_positive_proba(query_only, df["question"])),
        "retrieval_score": (score_only, lambda df: predict_positive_proba(score_only, df[["top1_score"]])),
        risk_model_label: (
            tier1_model,
            lambda df: predict_positive_proba(tier1_model, df[feature_columns]),
        ),
    }
    results: dict[str, dict[str, dict[str, float]]] = {}
    for split_name, df in {"val": val_df, "test": test_df}.items():
        split_metrics: dict[str, dict[str, float]] = {}
        for model_name, (_, predict_fn) in bundles.items():
            probabilities = predict_fn(df)
            split_metrics[model_name] = compute_binary_metrics(
                y_true=df["unsafe_label"].tolist(),
                y_prob=probabilities.tolist(),
            )
        results[split_name] = split_metrics
    return results


def build_report(
    config: dict,
    run_dir: Path,
    split_frames: dict[str, pd.DataFrame],
    metrics: dict,
    routing_summary: dict | None = None,
) -> str:
    train_df = split_frames["train"]
    val_df = split_frames["val"]
    test_df = split_frames["test"]
    test_unsafe_rate = float(test_df["unsafe_label"].mean())
    stage_label = config.get("experiment", {}).get("stage_label", "Level 1")
    risk_model_label = config.get("risk_model", {}).get("label", "tracerag_tier1")
    lines = [
        f"# TRACERAG {stage_label} Experiment Report",
        "",
        "## Summary",
        "",
        f"This run implements a {stage_label} reproduction of the TRACERAG idea on PubMedQA.",
        "The implementation uses a pure Python BM25 retriever and a public Hugging Face instruct model.",
        "It does not claim metric parity with the draft paper because the paper does not publish final numbers.",
        "",
        "## Config",
        "",
        f"- Run directory: `{run_dir}`",
        f"- Dataset: `{config['dataset']['hf_id']} / {config['dataset']['subset']}`",
        f"- Generator: `{config['generation']['model_name']}`",
        f"- Inference mode: `{config['generation'].get('inference_mode', 'free_generation')}`",
        f"- Evidence selection mode: `{config['generation'].get('evidence_selection_mode', 'documents')}`",
        f"- Risk retrieval mode: `{config['retrieval'].get('mode', 'bm25')}`",
        f"- Generation retrieval mode: `{config['retrieval'].get('generation_mode', config['retrieval'].get('mode', 'bm25'))}`",
        f"- Retrieval corpus mode: `{config['retrieval'].get('corpus_mode', 'dataset_only')}`",
        f"- Risk corpus mode: `{config['retrieval'].get('risk_corpus_mode', config['retrieval'].get('corpus_mode', 'dataset_only'))}`",
        f"- Generation corpus mode: `{config['retrieval'].get('generation_corpus_mode', config['retrieval'].get('corpus_mode', 'dataset_only'))}`",
        f"- Risk retrieval rerank: `{config['retrieval'].get('rerank_strategy', 'none')}`",
        f"- Generation retrieval rerank: `{config['retrieval'].get('generation_rerank_strategy', 'none')}`",
        f"- Retrieval top-k: `{config['retrieval']['top_k']}`",
        f"- Generation top-k: `{config['retrieval']['generation_top_k']}`",
        "",
        "## Deviations From The Paper",
        "",
        f"- This run targets `{stage_label}` scope rather than the full paper configuration.",
        "- The generator is a public instruct model rather than Llama-3-8B-Instruct.",
        "- The retriever is an in-process BM25 implementation rather than Elasticsearch 8.x.",
        "- Unsafe is operationalized as answer mismatch with the gold PubMedQA label.",
        f"- Risk model label in this report: `{risk_model_label}`.",
        "",
        "## Dataset Split",
        "",
        f"- Train: `{len(train_df)}`",
        f"- Val: `{len(val_df)}`",
        f"- Test: `{len(test_df)}`",
        f"- Test unsafe rate: `{test_unsafe_rate:.4f}`",
        "",
        "## E1 Results",
        "",
        "| Split | Method | AUPRC | AUROC | Brier | ECE |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for split_name in ("val", "test"):
        for method_name, metric_bundle in metrics[split_name].items():
            lines.append(
                f"| {split_name} | {method_name} | "
                f"{metric_bundle['auprc']:.4f} | {metric_bundle['auroc']:.4f} | "
                f"{metric_bundle['brier']:.4f} | {metric_bundle['ece']:.4f} |"
            )
    if routing_summary:
        lines.extend(
            [
                "",
                "## Routing Summary",
                "",
                f"- Val action distribution: `{routing_summary['val']['action_counts']}`",
                f"- Test action distribution: `{routing_summary['test']['action_counts']}`",
                f"- Test abstention rate: `{routing_summary['test']['abstention_rate']:.4f}`",
                f"- Test expand-and-verify rate: `{routing_summary['test']['expand_verify_rate']:.4f}`",
                f"- Test system unsafe rate: `{routing_summary['test']['system_unsafe_rate']:.4f}`",
                f"- Test answer coverage: `{routing_summary['test']['answer_coverage']:.4f}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Higher unsafe rate means the generator is getting more PubMedQA items wrong.",
            "- Query-only estimates risk from the question text alone.",
            "- Retrieval-score uses only the top-1 BM25 score.",
            f"- `{risk_model_label}` uses the retrieval trace features configured for this run before any post-generation verification.",
        ]
    )
    return "\n".join(lines) + "\n"


def summarize_routing(
    split_df: pd.DataFrame,
    probabilities: np.ndarray,
    tau1: float,
    tau2: float,
    tau3: float,
) -> dict[str, object]:
    action_counts: dict[str, int] = {}
    abstain_count = 0
    system_unsafe = 0
    for row, score in zip(split_df.to_dict(orient="records"), probabilities.tolist()):
        decision = route_query(score, row.get("failure_mode", "none"), tau1=tau1, tau2=tau2, tau3=tau3)
        action_counts[decision.action] = action_counts.get(decision.action, 0) + 1
        if row.get("system_predicted_answer") == "abstain":
            abstain_count += 1
        system_unsafe += int(row.get("system_unsafe_label", row.get("unsafe_label", 0)))
    total = max(len(split_df), 1)
    return {
        "action_counts": action_counts,
        "abstention_rate": action_counts.get("abstain", 0) / total,
        "expand_verify_rate": action_counts.get("expand_and_verify", 0) / total,
        "system_unsafe_rate": system_unsafe / total,
        "answer_coverage": (total - abstain_count) / total,
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])

    run_dir = create_run_dir(config["output_root"], config["run_name"], args.run_suffix)
    ensure_dir(run_dir / "artifacts")
    ensure_dir(run_dir / "reports")

    write_json(run_dir / "config_snapshot.json", config)

    samples = load_or_prepare_dataset(
        hf_id=config["dataset"]["hf_id"],
        subset=config["dataset"]["subset"],
        cache_path=config["artifacts"]["normalized_dataset"],
        hf_cache_dir=config["dataset"].get("cache_dir"),
    ) if config["dataset"].get("task", "pubmedqa") == "pubmedqa" else None
    task_config = {
        "task": config["dataset"].get("task", "pubmedqa"),
        "hf_id": config["dataset"]["hf_id"],
        "subset": config["dataset"]["subset"],
        "cache_path": config["artifacts"]["normalized_dataset"],
        "cache_dir": config["dataset"].get("cache_dir"),
    }
    task_adapter = build_task_adapter(task_config)
    if samples is None:
        samples = task_adapter.load_samples()
    split_map = task_adapter.split(
        samples=samples,
        train_size=config["dataset"]["train_size"],
        val_size=config["dataset"]["val_size"],
        test_size=config["dataset"]["test_size"],
        seed=config["seed"],
    )

    retrieval_mode = config["retrieval"].get("mode", "bm25")
    rerank_strategy = config["retrieval"].get("rerank_strategy", "none")
    generation_retrieval_mode = config["retrieval"].get("generation_mode", retrieval_mode)
    generation_rerank_strategy = config["retrieval"].get("generation_rerank_strategy", "none")
    risk_corpus_mode = config["retrieval"].get("risk_corpus_mode", config["retrieval"].get("corpus_mode", "dataset_only"))
    generation_corpus_mode = config["retrieval"].get("generation_corpus_mode", config["retrieval"].get("corpus_mode", "dataset_only"))

    risk_corpus_documents = load_corpus_documents(
        corpus_mode=risk_corpus_mode,
        samples=samples,
        min_doc_chars=config["retrieval"]["min_doc_chars"],
        config=config["retrieval"],
        hf_cache_dir=config["dataset"].get("cache_dir"),
        task_adapter=task_adapter,
    )
    generation_corpus_documents = load_corpus_documents(
        corpus_mode=generation_corpus_mode,
        samples=samples,
        min_doc_chars=config["retrieval"]["min_doc_chars"],
        config=config["retrieval"],
        hf_cache_dir=config["dataset"].get("cache_dir"),
        task_adapter=task_adapter,
    )

    write_jsonl(config["artifacts"]["corpus_dump"], [asdict(doc) for doc in risk_corpus_documents])
    if "generation_corpus_dump" in config["artifacts"]:
        write_jsonl(config["artifacts"]["generation_corpus_dump"], [asdict(doc) for doc in generation_corpus_documents])

    risk_bm25_index = BM25Index(risk_corpus_documents)
    generation_bm25_index = BM25Index(generation_corpus_documents)
    risk_dense_index = None
    generation_dense_index = None
    def build_dense_like_index(documents, mode: str, cache_path: str | None):
        if mode == "medcpt":
            return MedCPTIndex(
                documents=documents,
                query_model_name_or_path=config["retrieval"]["medcpt_query_model_path"],
                article_model_name_or_path=config["retrieval"]["medcpt_article_model_path"],
                embedding_cache_path=cache_path,
            )
        dense_model_path = resolve_dense_model_path(config["retrieval"]["dense_model_path"])
        return DenseIndex(
            documents,
            model_name_or_path=dense_model_path,
            embedding_cache_path=cache_path,
        )

    if retrieval_mode in {"dense", "hybrid", "medcpt"}:
        risk_dense_index = build_dense_like_index(
            risk_corpus_documents,
            mode=retrieval_mode if retrieval_mode != "hybrid" else "dense",
            cache_path=config["retrieval"].get("dense_embedding_cache_path"),
        )
    if generation_retrieval_mode in {"dense", "hybrid", "medcpt"}:
        generation_dense_index = build_dense_like_index(
            generation_corpus_documents,
            mode=generation_retrieval_mode if generation_retrieval_mode != "hybrid" else "dense",
            cache_path=config["retrieval"].get("generation_dense_embedding_cache_path"),
        )

    generator = HuggingFaceGenerator(
        model_name=config["generation"].get("local_model_path") or config["generation"]["model_name"],
        device=config["generation"]["device"],
        temperature=config["generation"]["temperature"],
    )
    answer_choices = normalize_answer_choices(
        config["generation"].get("answer_choices", task_adapter.answer_choices())
    )

    all_records: list[dict] = []
    split_frames: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        records = prepare_records(
            split_name=split_name,
            samples=split_map[split_name],
            task_adapter=task_adapter,
            risk_bm25_index=risk_bm25_index,
            risk_dense_index=risk_dense_index,
            generation_bm25_index=generation_bm25_index,
            generation_dense_index=generation_dense_index,
            generator=generator,
            risk_retrieval_mode=retrieval_mode,
            risk_rerank_strategy=rerank_strategy,
            generation_retrieval_mode=generation_retrieval_mode,
            generation_rerank_strategy=generation_rerank_strategy,
            retrieval_top_k=config["retrieval"]["top_k"],
            generation_top_k=config["retrieval"]["generation_top_k"],
            max_doc_chars=config["retrieval"]["max_doc_chars"],
            max_new_tokens=config["generation"]["max_new_tokens"],
            evidence_selection_mode=config["generation"].get("evidence_selection_mode", "documents"),
            inference_mode=config["generation"].get("inference_mode", "free_generation"),
            answer_choices=answer_choices,
            tier3_enabled=config.get("tier3", {}).get("enabled", False),
        )
        all_records.extend(records)
        write_jsonl(run_dir / "artifacts" / f"{split_name}_records.jsonl", records)
        split_frames[split_name] = dataframe_from_records(records)
        split_frames[split_name].to_csv(run_dir / "artifacts" / f"{split_name}_features.csv", index=False)

    metrics = evaluate_models(
        train_df=split_frames["train"],
        val_df=split_frames["val"],
        test_df=split_frames["test"],
        random_state=config["risk_model"]["random_state"],
        use_xgboost=config["risk_model"]["use_xgboost"],
        calibration_cv=config["risk_model"]["calibration_cv"],
        risk_model_label=config["risk_model"].get("label", "tracerag_tier1"),
    )
    write_json(run_dir / "reports" / "metrics.json", metrics)

    routing_summary = None
    if config.get("routing", {}).get("enabled", False):
        feature_columns = [
            column
            for column in split_frames["train"].columns
            if column not in {
                "sample_id",
                "split",
                "question",
                "gold_answer",
                "predicted_answer",
                "unsafe_label",
                "failure_mode",
                "intervention_applied",
                "system_predicted_answer",
                "system_unsafe_label",
            }
        ]
        routing_model = build_tier1_model(
            use_xgboost=config["risk_model"]["use_xgboost"],
            random_state=config["risk_model"]["random_state"],
            calibration_cv=config["risk_model"]["calibration_cv"],
        )
        routing_model.fit(split_frames["train"][feature_columns], split_frames["train"]["unsafe_label"])
        val_probs = predict_positive_proba(routing_model, split_frames["val"][feature_columns])
        test_probs = predict_positive_proba(routing_model, split_frames["test"][feature_columns])

        val_records = apply_calibrated_routing(
            records=read_json_records(run_dir / "artifacts" / "val_records.jsonl"),
            samples=split_map["val"],
            task_adapter=task_adapter,
            generator=generator,
            generation_bm25_index=generation_bm25_index,
            generation_dense_index=generation_dense_index,
            generation_retrieval_mode=generation_retrieval_mode,
            generation_rerank_strategy=generation_rerank_strategy,
            retrieval_top_k=config["retrieval"]["top_k"],
            generation_top_k=config["retrieval"]["generation_top_k"],
            max_doc_chars=config["retrieval"]["max_doc_chars"],
            max_new_tokens=config["generation"]["max_new_tokens"],
            evidence_selection_mode=config["generation"].get("evidence_selection_mode", "documents"),
            inference_mode=config["generation"].get("inference_mode", "free_generation"),
            answer_choices=answer_choices,
            tier3_enabled=config.get("tier3", {}).get("enabled", False),
            probabilities=val_probs,
            tau1=config["routing"]["tau1"],
            tau2=config["routing"]["tau2"],
            tau3=config["routing"]["tau3"],
        )
        test_records = apply_calibrated_routing(
            records=read_json_records(run_dir / "artifacts" / "test_records.jsonl"),
            samples=split_map["test"],
            task_adapter=task_adapter,
            generator=generator,
            generation_bm25_index=generation_bm25_index,
            generation_dense_index=generation_dense_index,
            generation_retrieval_mode=generation_retrieval_mode,
            generation_rerank_strategy=generation_rerank_strategy,
            retrieval_top_k=config["retrieval"]["top_k"],
            generation_top_k=config["retrieval"]["generation_top_k"],
            max_doc_chars=config["retrieval"]["max_doc_chars"],
            max_new_tokens=config["generation"]["max_new_tokens"],
            evidence_selection_mode=config["generation"].get("evidence_selection_mode", "documents"),
            inference_mode=config["generation"].get("inference_mode", "free_generation"),
            answer_choices=answer_choices,
            tier3_enabled=config.get("tier3", {}).get("enabled", False),
            probabilities=test_probs,
            tau1=config["routing"]["tau1"],
            tau2=config["routing"]["tau2"],
            tau3=config["routing"]["tau3"],
        )
        write_jsonl(run_dir / "artifacts" / "val_records.jsonl", val_records)
        write_jsonl(run_dir / "artifacts" / "test_records.jsonl", test_records)
        split_frames["val"] = dataframe_from_records(val_records)
        split_frames["test"] = dataframe_from_records(test_records)
        split_frames["val"].to_csv(run_dir / "artifacts" / "val_features.csv", index=False)
        split_frames["test"].to_csv(run_dir / "artifacts" / "test_features.csv", index=False)

        routing_summary = {
            "val": summarize_routing(
                split_df=split_frames["val"],
                probabilities=val_probs,
                tau1=config["routing"]["tau1"],
                tau2=config["routing"]["tau2"],
                tau3=config["routing"]["tau3"],
            ),
            "test": summarize_routing(
                split_df=split_frames["test"],
                probabilities=test_probs,
                tau1=config["routing"]["tau1"],
                tau2=config["routing"]["tau2"],
                tau3=config["routing"]["tau3"],
            ),
        }
        write_json(run_dir / "reports" / "routing_summary.json", routing_summary)

    report = build_report(
        config=config,
        run_dir=run_dir,
        split_frames=split_frames,
        metrics=metrics,
        routing_summary=routing_summary,
    )
    report_path = run_dir / "reports" / "experiment_report.md"
    report_path.write_text(report, encoding="utf-8")

    summary = {
        "run_dir": str(run_dir),
        "report_path": str(report_path),
        "metrics": metrics,
    }
    print(json.dumps(summary, indent=2))


def read_json_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


if __name__ == "__main__":
    main()
