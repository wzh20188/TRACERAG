from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def expected_calibration_error(y_true: list[int], y_prob: list[float], bins: int = 10) -> float:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if math.isclose(right, 1.0):
            mask = (y_prob_arr >= left) & (y_prob_arr <= right)
        else:
            mask = (y_prob_arr >= left) & (y_prob_arr < right)
        if not np.any(mask):
            continue
        bucket_true = y_true_arr[mask].mean()
        bucket_prob = y_prob_arr[mask].mean()
        error += abs(bucket_true - bucket_prob) * mask.mean()
    return float(error)


def compute_binary_metrics(y_true: list[int], y_prob: list[float]) -> dict[str, float]:
    metrics = {
        "positive_rate": float(np.mean(y_true)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": float(expected_calibration_error(y_true, y_prob)),
    }
    if len(set(y_true)) > 1:
        metrics["auroc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["auroc"] = float("nan")
    return metrics
