from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation import compute_binary_classification_metrics


TARGET_RECALL = 0.95
THRESHOLD_OPERATOR = ">="
SELECTION_SPLIT = "validation"
SELECTION_RULE = "max_precision_subject_to_recall_ge_0.95"


def generate_candidate_thresholds(scores) -> np.ndarray:
    score_array = _as_finite_float_array(scores)
    return np.sort(np.unique(score_array))[::-1]


def threshold_curve_dataframe(
    y_true,
    scores,
    thresholds=None,
) -> pd.DataFrame:
    y_true_array = np.asarray(y_true, dtype=int)
    score_array = _as_finite_float_array(scores)
    candidate_thresholds = (
        generate_candidate_thresholds(score_array)
        if thresholds is None
        else _as_finite_float_array(thresholds)
    )

    rows = [
        metrics_at_threshold(y_true_array, score_array, threshold)
        for threshold in candidate_thresholds
    ]
    return pd.DataFrame(rows).sort_values(
        "threshold",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)


def metrics_at_threshold(y_true, scores, threshold: float) -> dict[str, Any]:
    y_true_array = np.asarray(y_true, dtype=int)
    score_array = _as_finite_float_array(scores)
    predictions = (score_array >= threshold).astype(int)
    metrics, confusion, _ = compute_binary_classification_metrics(
        y_true=y_true_array,
        scores=score_array,
        predictions=predictions,
    )
    predicted_positive = int(predictions.sum())
    predicted_negative = int(len(predictions) - predicted_positive)
    return {
        "threshold": float(threshold),
        **metrics,
        **confusion,
        "predicted_positive": predicted_positive,
        "predicted_negative": predicted_negative,
        "positive_prediction_rate": (
            float(predicted_positive / len(predictions)) if len(predictions) else 0.0
        ),
    }


def select_threshold(
    curve_df: pd.DataFrame,
    target_recall: float = TARGET_RECALL,
    tolerance: float = 1e-12,
) -> tuple[pd.Series, bool]:
    if curve_df.empty:
        raise ValueError("Curva de thresholds vazia.")

    feasible_df = curve_df[curve_df["recall"] >= target_recall - tolerance]
    target_recall_achieved = not feasible_df.empty
    selection_pool = feasible_df if target_recall_achieved else curve_df
    sort_columns = (
        ["precision", "f1", "threshold"]
        if target_recall_achieved
        else ["recall", "precision", "f1", "threshold"]
    )
    selected_df = selection_pool.sort_values(
        sort_columns,
        ascending=[False] * len(sort_columns),
        kind="mergesort",
    )
    return selected_df.iloc[0], bool(target_recall_achieved)


def compare_baseline_and_selected(
    experiment_id: str,
    model: str,
    representation: str,
    score_type: str,
    baseline_threshold: float,
    selected_row: pd.Series,
    baseline_row: dict[str, Any],
    target_recall: float = TARGET_RECALL,
) -> dict[str, Any]:
    selected_metrics = selected_row.to_dict()
    return {
        "experiment_id": f"{experiment_id}_recall95_threshold",
        "source_baseline_experiment": experiment_id,
        "model": model,
        "representation": representation,
        "score_type": score_type,
        "baseline_threshold": float(baseline_threshold),
        "selected_threshold": float(selected_metrics["threshold"]),
        "threshold_operator": THRESHOLD_OPERATOR,
        "target_recall": float(target_recall),
        "baseline_recall": float(baseline_row["recall"]),
        "selected_recall": float(selected_metrics["recall"]),
        "recall_delta": float(selected_metrics["recall"] - baseline_row["recall"]),
        "baseline_precision": float(baseline_row["precision"]),
        "selected_precision": float(selected_metrics["precision"]),
        "precision_delta": float(
            selected_metrics["precision"] - baseline_row["precision"]
        ),
        "baseline_f1": float(baseline_row["f1"]),
        "selected_f1": float(selected_metrics["f1"]),
        "baseline_fnr": float(baseline_row["fnr"]),
        "selected_fnr": float(selected_metrics["fnr"]),
        "baseline_fn": int(baseline_row["fn"]),
        "selected_fn": int(selected_metrics["fn"]),
        "fn_reduction": int(baseline_row["fn"] - selected_metrics["fn"]),
        "baseline_fp": int(baseline_row["fp"]),
        "selected_fp": int(selected_metrics["fp"]),
        "fp_increase": int(selected_metrics["fp"] - baseline_row["fp"]),
        "selection_split": SELECTION_SPLIT,
        "selection_rule": SELECTION_RULE,
        "target_recall_achieved": bool(
            selected_metrics["recall"] >= target_recall - 1e-12
        ),
    }


def tuned_predictions_dataframe(
    prediction_df: pd.DataFrame,
    baseline_threshold: float,
    selected_threshold: float,
) -> pd.DataFrame:
    validate_prediction_frame(prediction_df)
    score_array = _as_finite_float_array(prediction_df["score"])
    return pd.DataFrame(
        {
            "row_id": prediction_df["row_id"].astype(int).tolist(),
            "url": prediction_df["url"].tolist(),
            "label": prediction_df["label"].astype(int).tolist(),
            "score": score_array,
            "baseline_prediction": (score_array >= baseline_threshold).astype(int),
            "tuned_prediction": (score_array >= selected_threshold).astype(int),
            "baseline_threshold": float(baseline_threshold),
            "selected_threshold": float(selected_threshold),
        }
    )


def validate_prediction_frame(prediction_df: pd.DataFrame) -> None:
    required_columns = {"row_id", "url", "label", "score", "prediction"}
    missing_columns = required_columns - set(prediction_df.columns)
    if missing_columns:
        raise ValueError(f"Predictions sem colunas obrigatorias: {missing_columns}")
    expected_row_ids = list(range(len(prediction_df)))
    if prediction_df["row_id"].astype(int).tolist() != expected_row_ids:
        raise ValueError("row_id das predictions nao esta sequencial.")
    labels = set(prediction_df["label"].astype(int).unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError("Labels das predictions devem estar em {0, 1}.")
    score_array = _as_finite_float_array(prediction_df["score"])
    if len(score_array) != len(prediction_df):
        raise ValueError("Quantidade de scores difere das predictions.")


def validate_probability_scores(scores) -> None:
    score_array = _as_finite_float_array(scores)
    if ((score_array < 0.0) | (score_array > 1.0)).any():
        raise ValueError("Scores probabilisticos devem estar no intervalo [0, 1].")


def assert_ranking_metrics_invariant(
    baseline_metrics: dict[str, Any],
    selected_metrics: dict[str, Any],
    tolerance: float = 1e-12,
) -> None:
    for metric_name in ["average_precision", "pr_auc"]:
        if not np.isclose(
            float(baseline_metrics[metric_name]),
            float(selected_metrics[metric_name]),
            rtol=0.0,
            atol=tolerance,
        ):
            raise ValueError(f"{metric_name} deveria permanecer invariante.")


def _as_finite_float_array(values) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError("Scores/thresholds devem ser vetores unidimensionais.")
    if not np.isfinite(array).all():
        raise ValueError("Scores/thresholds possuem valores nao finitos.")
    return array
