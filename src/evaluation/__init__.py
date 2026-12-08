from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


POSITIVE_LABEL = 1
DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, float]
    confusion_matrix: dict[str, int]
    scores: np.ndarray
    predictions: np.ndarray
    inference_time_seconds: float
    precision_recall_curve: dict[str, list[float]]


def score_and_evaluate(
    y_true,
    score_function: Callable[[], np.ndarray],
    threshold: float = DEFAULT_THRESHOLD,
) -> EvaluationResult:
    """
    Measures inference time, computes phishing-positive metrics and predictions.
    """
    start_time = time.perf_counter()
    scores = np.asarray(score_function(), dtype=float)
    predictions = (scores >= threshold).astype(int)
    inference_time_seconds = time.perf_counter() - start_time

    metrics, confusion, pr_curve = compute_binary_classification_metrics(
        y_true=y_true,
        scores=scores,
        predictions=predictions,
    )

    return EvaluationResult(
        metrics=metrics,
        confusion_matrix=confusion,
        scores=scores,
        predictions=predictions,
        inference_time_seconds=inference_time_seconds,
        precision_recall_curve=pr_curve,
    )


def compute_binary_classification_metrics(
    y_true,
    scores,
    predictions,
) -> tuple[dict[str, float], dict[str, int], dict[str, list[float]]]:
    """
    Computes metrics with phishing (label 1) as the positive class.
    """
    y_true_array = np.asarray(y_true, dtype=int)
    score_array = np.asarray(scores, dtype=float)
    prediction_array = np.asarray(predictions, dtype=int)

    tn, fp, fn, tp = confusion_matrix(
        y_true_array,
        prediction_array,
        labels=[0, 1],
    ).ravel()

    precision_curve, recall_curve, thresholds = precision_recall_curve(
        y_true_array,
        score_array,
        pos_label=POSITIVE_LABEL,
    )
    pr_auc = auc(recall_curve, precision_curve)
    average_precision = average_precision_score(
        y_true_array,
        score_array,
        pos_label=POSITIVE_LABEL,
    )
    fnr = fn / (fn + tp) if (fn + tp) else 0.0

    metrics = {
        "recall": float(recall_score(
            y_true_array,
            prediction_array,
            pos_label=POSITIVE_LABEL,
            zero_division=0,
        )),
        "fnr": float(fnr),
        "precision": float(precision_score(
            y_true_array,
            prediction_array,
            pos_label=POSITIVE_LABEL,
            zero_division=0,
        )),
        "f1": float(f1_score(
            y_true_array,
            prediction_array,
            pos_label=POSITIVE_LABEL,
            zero_division=0,
        )),
        "accuracy": float(accuracy_score(y_true_array, prediction_array)),
        "average_precision": float(average_precision),
        "pr_auc": float(pr_auc),
    }
    confusion = {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    pr_curve = {
        "precision": precision_curve.astype(float).tolist(),
        "recall": recall_curve.astype(float).tolist(),
        "thresholds": thresholds.astype(float).tolist(),
    }

    return metrics, confusion, pr_curve


def metrics_row(
    experiment_id: str,
    model: str,
    representation: str,
    train_split: str,
    evaluation_split: str,
    threshold: float,
    score_type: str,
    random_state: int,
    train_rows: int,
    evaluation_rows: int,
    feature_count: int,
    metrics: dict[str, float],
    confusion: dict[str, int],
    train_time_seconds: float,
    inference_time_seconds: float,
    model_path: str,
    model_fingerprint: str,
    created_at: str,
    threshold_operator: str = ">=",
) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "model": model,
        "representation": representation,
        "train_split": train_split,
        "evaluation_split": evaluation_split,
        "threshold": threshold,
        "threshold_operator": threshold_operator,
        "score_type": score_type,
        "random_state": random_state,
        "train_rows": train_rows,
        "evaluation_rows": evaluation_rows,
        "feature_count": feature_count,
        **metrics,
        **confusion,
        "train_time_seconds": train_time_seconds,
        "inference_time_seconds": inference_time_seconds,
        "model_path": model_path,
        "model_fingerprint": model_fingerprint,
        "created_at": created_at,
    }
