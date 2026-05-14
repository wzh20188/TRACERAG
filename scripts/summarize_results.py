from __future__ import annotations

import json
from pathlib import Path


RUNS = {
    "pubmedqa_medcpt_skeleton": "/home/machenhao/TUS/NLP/outputs/runs/20260506_180351_pubmedqa_medcpt_skeleton_smoke/reports/metrics.json",
    "pubmedqa_medcpt_tier3_routing_v1": None,
    "pubmedqa_medcpt_tier3_routing_v2": None,
    "medqa_skeleton": None,
}


def main() -> None:
    summary = {}
    for name, path in RUNS.items():
        if path is None or not Path(path).exists():
            summary[name] = {"status": "missing"}
            continue
        metrics = json.loads(Path(path).read_text())
        tracerag_key = [k for k in metrics["test"].keys() if k not in ("query_only", "retrieval_score")][0]
        summary[name] = {
            "status": "ok",
            "test_positive_rate": metrics["test"]["query_only"]["positive_rate"],
            "test_tracerag_key": tracerag_key,
            "test_tracerag_auprc": metrics["test"][tracerag_key]["auprc"],
            "test_tracerag_auroc": metrics["test"][tracerag_key]["auroc"],
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
