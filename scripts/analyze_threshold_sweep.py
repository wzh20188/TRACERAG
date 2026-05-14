from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tracerag.risk_model.train import build_tier1_model, predict_positive_proba
from tracerag.routing.policy import route_query


def load_split(run_dir: Path, split: str) -> pd.DataFrame:
    return pd.read_csv(run_dir / "artifacts" / f"{split}_features.csv")


def system_metrics(df: pd.DataFrame, probabilities, tau1: float, tau2: float, tau3: float) -> dict[str, float | dict]:
    action_counts: dict[str, int] = {}
    abstain_count = 0
    answered = 0
    unsafe_answered = 0
    system_unsafe = 0
    for row, score in zip(df.to_dict(orient="records"), probabilities.tolist()):
        decision = route_query(score, row.get("failure_mode", "none"), tau1=tau1, tau2=tau2, tau3=tau3)
        action_counts[decision.action] = action_counts.get(decision.action, 0) + 1

        if decision.action == "abstain":
            abstain_count += 1
            system_unsafe += 1
            continue

        answered += 1
        unsafe = int(row.get("unsafe_label", 0))
        unsafe_answered += unsafe
        system_unsafe += unsafe

    total = max(len(df), 1)
    return {
        "tau1": tau1,
        "tau2": tau2,
        "tau3": tau3,
        "action_counts": action_counts,
        "abstention_rate": abstain_count / total,
        "answer_coverage": answered / total,
        "unsafe_among_answered": (unsafe_answered / answered) if answered else 1.0,
        "system_unsafe_rate": system_unsafe / total,
    }


def main() -> None:
    run_dir = Path(sys.argv[1])
    train_df = load_split(run_dir, "train")
    val_df = load_split(run_dir, "val")
    test_df = load_split(run_dir, "test")

    feature_columns = [
        c for c in train_df.columns
        if c not in {"sample_id", "split", "question", "gold_answer", "predicted_answer", "unsafe_label", "failure_mode", "intervention_applied", "system_predicted_answer", "system_unsafe_label"}
    ]

    model = build_tier1_model(use_xgboost=True, random_state=42, calibration_cv=3)
    model.fit(train_df[feature_columns], train_df["unsafe_label"])

    val_probs = predict_positive_proba(model, val_df[feature_columns])
    test_probs = predict_positive_proba(model, test_df[feature_columns])

    configs = [
        (0.15, 0.35, 0.55),
        (0.2, 0.4, 0.6),
        (0.25, 0.5, 0.75),
        (0.3, 0.55, 0.8),
        (0.35, 0.6, 0.85),
    ]

    results = []
    for tau1, tau2, tau3 in configs:
        val_summary = system_metrics(val_df, val_probs, tau1, tau2, tau3)
        test_summary = system_metrics(test_df, test_probs, tau1, tau2, tau3)
        results.append({"val": val_summary, "test": test_summary})

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
