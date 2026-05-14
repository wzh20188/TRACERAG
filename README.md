# TRACERAG

Pre-generation evidence-state risk triage for medical question answering with retrieval-augmented generation.

TRACERAG is a research prototype for medical RAG safety. Instead of waiting until an answer has already been generated, it looks at the retrieval trace first: retrieved passages, scores, rank gaps, evidence agreement, provenance-like signals, contradiction features, and optional judge scores. These features are used to estimate the risk that a fixed RAG system will produce an unsafe answer, predict the likely retrieval-side failure mode, and route the query to generation, re-retrieval, evidence expansion with verification, or abstention.

This repository contains the core implementation used for the project paper:

**TRACERAG: Pre-Generation Evidence-State Risk Triage for Medical Question Answering with Retrieval-Augmented Generation**

## Scope

TRACERAG is designed as a lightweight retrieval-side triage layer for medical QA systems. It targets retrieval-conditioned failures such as insufficient evidence, contradictory evidence, stale evidence, or weak provenance. It does not replace post-generation verification, especially for generator-override failures where adequate evidence is retrieved but the language model ignores or misuses it.

This code is for research and evaluation only. It is not a clinical decision support system.

## Method Overview

Given a query, retriever, top-k evidence set, retrieval trace, and generator-policy pair, TRACERAG estimates:

```text
P(unsafe answer | query, evidence, retrieval trace, generator, policy)
```

The pipeline has four main stages:

1. **Retrieve evidence**
   - BM25 lexical retrieval
   - Dense retrieval
   - MedCPT biomedical dense retrieval
   - Hybrid reciprocal-rank fusion

2. **Extract retrieval-trace features**
   - Tier 1: cheap retrieval metadata, including scores, rank gap, source agreement, source entropy, recency-like statistics, and overlap
   - Tier 2: bounded biomedical inference, including contradiction ratio, facet coverage, and assertion consistency
   - Tier 3: optional generator or judge-based sufficiency and evidence-quality features

3. **Train calibrated risk models**
   - Query-only baseline
   - Retrieval-score baseline
   - TRACERAG feature model
   - XGBoost with calibration when enabled

4. **Route queries**
   - `generate` for low-risk cases
   - `re_retrieve` for likely insufficiency or stale evidence
   - `expand_and_verify` for higher-risk cases
   - `abstain` for critical risk

## Repository Structure

```text
.
+-- configs/                  # Experiment YAML files
+-- scripts/
|   +-- run_level1.py          # Main experiment runner
|   +-- analyze_threshold_sweep.py
|   +-- summarize_results.py
+-- src/tracerag/
|   +-- data/                  # PubMedQA and MedQA loaders
|   +-- evaluation/            # Metrics
|   +-- features/              # Tier 1/2/3 and disagreement features
|   +-- generation/            # Hugging Face generator and evidence selection
|   +-- retrieval/             # BM25, dense, MedCPT, hybrid retrieval
|   +-- risk_model/            # Risk model training helpers
|   +-- routing/               # Intervention policy
|   +-- tasks/                 # Task adapters
|   +-- utils/
+-- requirements.txt
+-- PACKING_NOTE.md
```

The package intentionally excludes raw datasets, processed datasets, model weights, run outputs, caches, and generated reports.

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/wzh20188/TRACERAG.git
cd TRACERAG

python -m venv .venv
source .venv/bin/activate  # Windows Git Bash

pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Data and Models

The experiment configs use Hugging Face datasets and models. Before running, check the paths in the selected YAML file:

- `dataset.cache_dir`
- `artifacts.normalized_dataset`
- `retrieval.dense_embedding_cache_path`
- `generation.local_model_path`
- `retrieval.medcpt_query_model_path`
- `retrieval.medcpt_article_model_path`

Several configs contain absolute paths from the original experiment environment. Replace them with paths that exist on your machine, or remove `local_model_path` so Transformers can download the model from Hugging Face.

The main datasets used by the project are:

- PubMedQA: `qiaojin/PubMedQA`
- MedQA: `bigbio/med_qa`, or a local MedQA JSONL copy

The main generator configuration uses Qwen2.5 Instruct models. MedCPT configs expect the NCBI MedCPT query and article encoders.

## Running Experiments

Run a PubMedQA BM25 baseline:

```bash
python scripts/run_level1.py --config configs/level1_pubmedqa.yaml
```

Run a PubMedQA MedCPT + Tier 3 + routing experiment:

```bash
python scripts/run_level1.py --config configs/pubmedqa_medcpt_tier3_routing.yaml
```

Run a MedQA MedCPT + Tier 3 + routing experiment:

```bash
python scripts/run_level1.py --config configs/medqa_medcpt_tier3_routing.yaml
```

Add a suffix to the timestamped output directory:

```bash
python scripts/run_level1.py \
  --config configs/pubmedqa_medcpt_tier3_routing.yaml \
  --run-suffix smoke
```

Each run writes artifacts under `outputs/runs/<timestamp>_<run_name>/`.

## Outputs

A completed run produces:

- `config_snapshot.json`: the exact config used for the run
- `artifacts/train_records.jsonl`, `val_records.jsonl`, `test_records.jsonl`
- `artifacts/*_features.csv`: extracted risk features and labels
- `reports/metrics.json`: AUROC, AUPRC, ECE, and related metrics
- `reports/routing_summary.json`: routing action counts, coverage, abstention, and unsafe rate when routing is enabled
- `reports/experiment_report.md`: generated run report

## Paper Results Summary

The accompanying paper reports the following poster-level findings:

- PubMedQA answer-quality path: 43.0% unsafe rate with full coverage
- PubMedQA full TRACERAG system: 52.0% unsafe rate, 85.0% coverage, 12.0% abstention
- PubMedQA calibrated routing: 55.0% unsafe rate, 92.0% coverage, 10.0% abstention
- MedQA skeleton transfer: 38.0% unsafe rate, 100.0% coverage
- MedQA full TRACERAG transfer: 40.0% unsafe rate, 87.0% coverage, 15.0% abstention
- Failure taxonomy: 72.0% recall for retrieval insufficiency, 75.0% recall for contradiction, and 25.0% recall for generator override
- Tier 1 features recover about 85.0% of the Tier 3 AUPRC signal in the poster summary

These numbers support the main scoped claim: cheap retrieval-trace features can expose many evidence-state failures before generation, while generator-override failures still require complementary post-generation checking.

## Configuration Notes

Important config fields:

- `dataset.task`: `pubmedqa` or `medqa`
- `retrieval.mode`: `bm25`, `dense`, `hybrid`, or `medcpt`
- `retrieval.top_k`: number of passages used for risk features
- `retrieval.generation_top_k`: number of passages used in the generation prompt
- `generation.inference_mode`: `free_generation` or `choice_scoring`
- `generation.evidence_selection_mode`: `documents`, `support_sentences`, or `support_passages`
- `risk_model.use_xgboost`: use XGBoost risk model when true
- `tier3.enabled`: enable generator/judge-style Tier 3 features
- `routing.enabled`: enable calibrated intervention routing
- `routing.tau1`, `tau2`, `tau3`: risk thresholds for the intervention ladder

## Limitations

- The current implementation uses answer correctness as the automatic unsafe label proxy.
- Some Tier 2 and Tier 3 signals are lightweight approximations of the paper-level schema.
- Generator-override failures are outside the main retrieval-side risk scope.
- Cross-dataset transfer from PubMedQA to MedQA requires stronger calibration.
- Reproducing the full experiments requires local model weights or Hugging Face access.

## Citation

If you use this project, please cite the accompanying project paper:

```bibtex
@misc{wu2026tracerag,
  title = {TRACERAG: Pre-Generation Evidence-State Risk Triage for Medical Question Answering with Retrieval-Augmented Generation},
  author = {Wu, Yanchen and Zhang, Shulun and Wu, Zihang},
  year = {2026},
  institution = {The Chinese University of Hong Kong, Shenzhen}
}
```
