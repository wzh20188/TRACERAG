from __future__ import annotations

from tracerag.tasks.medqa_task import MedQATaskAdapter
from tracerag.tasks.pubmedqa_task import PubMedQATaskAdapter


def build_task_adapter(config: dict):
    task_name = config.get("task", "pubmedqa")
    if task_name == "pubmedqa":
        return PubMedQATaskAdapter(
            hf_id=config["hf_id"],
            subset=config["subset"],
            cache_path=config["cache_path"],
            hf_cache_dir=config.get("cache_dir"),
        )
    if task_name == "medqa":
        return MedQATaskAdapter(
            hf_id=config["hf_id"],
            subset=config["subset"],
            cache_path=config["cache_path"],
            hf_cache_dir=config.get("cache_dir"),
            local_medqa_root=config.get("local_medqa_root"),
        )
    raise ValueError(f"Unsupported task adapter: {task_name}")
