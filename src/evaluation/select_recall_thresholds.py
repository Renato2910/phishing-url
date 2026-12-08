from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    EXTERNAL_DATA_PATH,
    EXTERNAL_LEXICAL_FEATURES_PATH,
    EXTERNAL_TFIDF_FEATURES_PATH,
    LOGREG_LEXICAL_VALIDATION_PREDICTIONS_PATH,
    LOGREG_TFIDF_VALIDATION_PREDICTIONS_PATH,
    LINEAR_SVM_LEXICAL_VALIDATION_PREDICTIONS_PATH,
    LINEAR_SVM_TFIDF_VALIDATION_PREDICTIONS_PATH,
    MODEL_RESULTS_PATH,
    RANDOM_FOREST_LEXICAL_VALIDATION_PREDICTIONS_PATH,
    TEMPORAL_DATA_PATH,
    TEMPORAL_LEXICAL_FEATURES_PATH,
    TEMPORAL_TFIDF_FEATURES_PATH,
    TEST_DATA_PATH,
    TEST_LEXICAL_FEATURES_PATH,
    TEST_TFIDF_FEATURES_PATH,
    THRESHOLD_CURVES_DIR,
    THRESHOLD_EXPERIMENTS_DIR,
    THRESHOLD_SELECTION_PATH,
    THRESHOLD_TUNED_PREDICTIONS_DIR,
    XGBOOST_LEXICAL_VALIDATION_PREDICTIONS_PATH,
)
from src.evaluation.threshold_selection import (
    SELECTION_RULE,
    SELECTION_SPLIT,
    TARGET_RECALL,
    THRESHOLD_OPERATOR,
    assert_ranking_metrics_invariant,
    compare_baseline_and_selected,
    generate_candidate_thresholds,
    metrics_at_threshold,
    select_threshold,
    threshold_curve_dataframe,
    tuned_predictions_dataframe,
    validate_prediction_frame,
    validate_probability_scores,
)


BASELINE_PREDICTION_PATHS = {
    "logreg_lexical_baseline": LOGREG_LEXICAL_VALIDATION_PREDICTIONS_PATH,
    "logreg_tfidf_baseline": LOGREG_TFIDF_VALIDATION_PREDICTIONS_PATH,
    "linear_svm_lexical_baseline": LINEAR_SVM_LEXICAL_VALIDATION_PREDICTIONS_PATH,
    "linear_svm_tfidf_baseline": LINEAR_SVM_TFIDF_VALIDATION_PREDICTIONS_PATH,
    "random_forest_lexical_baseline": RANDOM_FOREST_LEXICAL_VALIDATION_PREDICTIONS_PATH,
    "xgboost_lexical_baseline": XGBOOST_LEXICAL_VALIDATION_PREDICTIONS_PATH,
}

FORBIDDEN_INPUT_PATHS = {
    TEST_DATA_PATH,
    TEST_LEXICAL_FEATURES_PATH,
    TEST_TFIDF_FEATURES_PATH,
    EXTERNAL_DATA_PATH,
    EXTERNAL_LEXICAL_FEATURES_PATH,
    EXTERNAL_TFIDF_FEATURES_PATH,
    TEMPORAL_DATA_PATH,
    TEMPORAL_LEXICAL_FEATURES_PATH,
    TEMPORAL_TFIDF_FEATURES_PATH,
}


def select_recall_thresholds() -> pd.DataFrame:
    read_paths = set(BASELINE_PREDICTION_PATHS.values()) | {MODEL_RESULTS_PATH}
    _assert_no_forbidden_inputs(read_paths)

    model_results_df = pd.read_csv(MODEL_RESULTS_PATH)
    _validate_model_results(model_results_df)

    THRESHOLD_SELECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_CURVES_DIR.mkdir(parents=True, exist_ok=True)
    THRESHOLD_EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    THRESHOLD_TUNED_PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    selection_rows: list[dict[str, Any]] = []
    for source_experiment, predictions_path in BASELINE_PREDICTION_PATHS.items():
        metadata = _metadata_for_experiment(model_results_df, source_experiment)
        prediction_df = pd.read_csv(predictions_path)
        result = _process_experiment(
            source_experiment=source_experiment,
            metadata=metadata,
            prediction_df=prediction_df,
        )
        selection_rows.append(result)

    selection_df = pd.DataFrame(selection_rows)
    selection_df.to_csv(THRESHOLD_SELECTION_PATH, index=False)
    print(f"threshold_selection: modelos={len(selection_df)} arquivo={THRESHOLD_SELECTION_PATH}")
    return selection_df


def _process_experiment(
    source_experiment: str,
    metadata: pd.Series,
    prediction_df: pd.DataFrame,
) -> dict[str, Any]:
    validate_prediction_frame(prediction_df)
    score_type = str(metadata["score_type"])
    scores = prediction_df["score"].astype(float).to_numpy()
    y_true = prediction_df["label"].astype(int).to_numpy()
    if score_type == "probability":
        validate_probability_scores(scores)

    baseline_threshold = float(metadata["threshold"])
    candidate_thresholds = generate_candidate_thresholds(scores)
    curve_df = threshold_curve_dataframe(
        y_true=y_true,
        scores=scores,
        thresholds=candidate_thresholds,
    )
    curve_path = THRESHOLD_CURVES_DIR / f"{source_experiment}_threshold_curve.csv"
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    curve_df.to_csv(curve_path, index=False)

    selected_row, target_recall_achieved = select_threshold(
        curve_df,
        target_recall=TARGET_RECALL,
    )
    baseline_metrics = metrics_at_threshold(y_true, scores, baseline_threshold)
    selected_metrics = selected_row.to_dict()
    assert_ranking_metrics_invariant(baseline_metrics, selected_metrics)

    selection_row = compare_baseline_and_selected(
        experiment_id=source_experiment,
        model=str(metadata["model"]),
        representation=str(metadata["representation"]),
        score_type=score_type,
        baseline_threshold=baseline_threshold,
        selected_row=selected_row,
        baseline_row=baseline_metrics,
        target_recall=TARGET_RECALL,
    )
    selection_row["source_baseline_experiment"] = source_experiment
    selection_row["candidate_threshold_count"] = int(len(candidate_thresholds))
    selection_row["target_recall_achieved"] = bool(target_recall_achieved)

    tuned_df = tuned_predictions_dataframe(
        prediction_df=prediction_df,
        baseline_threshold=baseline_threshold,
        selected_threshold=float(selected_metrics["threshold"]),
    )
    tuned_predictions_path = (
        THRESHOLD_TUNED_PREDICTIONS_DIR / f"{source_experiment}_validation_recall95.csv"
    )
    tuned_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    tuned_df.to_csv(tuned_predictions_path, index=False)

    payload = {
        "experiment_id": selection_row["experiment_id"],
        "source_baseline_experiment": source_experiment,
        "selection_split": SELECTION_SPLIT,
        "target_recall": TARGET_RECALL,
        "selection_rule": SELECTION_RULE,
        "score_type": score_type,
        "baseline_threshold": baseline_threshold,
        "selected_threshold": float(selected_metrics["threshold"]),
        "threshold_operator": THRESHOLD_OPERATOR,
        "baseline_metrics": _json_metrics(baseline_metrics),
        "selected_metrics": _json_metrics(selected_metrics),
        "tradeoff": {
            "recall_delta": selection_row["recall_delta"],
            "precision_delta": selection_row["precision_delta"],
            "fn_reduction": selection_row["fn_reduction"],
            "fp_increase": selection_row["fp_increase"],
            "baseline_predicted_positive": int(baseline_metrics["predicted_positive"]),
            "selected_predicted_positive": int(selected_metrics["predicted_positive"]),
            "baseline_predicted_negative": int(baseline_metrics["predicted_negative"]),
            "selected_predicted_negative": int(selected_metrics["predicted_negative"]),
            "baseline_positive_prediction_rate": float(
                baseline_metrics["positive_prediction_rate"]
            ),
            "selected_positive_prediction_rate": float(
                selected_metrics["positive_prediction_rate"]
            ),
        },
        "candidate_threshold_count": int(len(candidate_thresholds)),
        "curve_path": str(curve_path),
        "tuned_predictions_path": str(tuned_predictions_path),
        "target_recall_achieved": bool(target_recall_achieved),
        "validation_checks": {
            "used_only_validation_predictions": True,
            "forbidden_inputs_loaded": False,
            "threshold_operator_is_greater_equal": THRESHOLD_OPERATOR == ">=",
            "average_precision_invariant": True,
            "pr_auc_invariant": True,
            "prediction_rows_preserved": len(tuned_df) == len(prediction_df),
            "row_id_preserved": tuned_df["row_id"].tolist()
            == prediction_df["row_id"].astype(int).tolist(),
            "url_preserved": tuned_df["url"].tolist() == prediction_df["url"].tolist(),
            "label_preserved": tuned_df["label"].astype(int).tolist()
            == prediction_df["label"].astype(int).tolist(),
        },
        "validation_passed": bool(
            len(tuned_df) == len(prediction_df)
            and int(selected_metrics["predicted_positive"])
            + int(selected_metrics["predicted_negative"])
            == len(prediction_df)
        ),
    }
    experiment_path = THRESHOLD_EXPERIMENTS_DIR / f"{source_experiment}_threshold.json"
    experiment_path.parent.mkdir(parents=True, exist_ok=True)
    with open(experiment_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, ensure_ascii=False)
    return selection_row


def _metadata_for_experiment(
    model_results_df: pd.DataFrame,
    experiment_id: str,
) -> pd.Series:
    rows = model_results_df[model_results_df["experiment_id"] == experiment_id]
    if len(rows) != 1:
        raise ValueError(f"Experimento ausente ou duplicado em model_results: {experiment_id}")
    return rows.iloc[0]


def _validate_model_results(model_results_df: pd.DataFrame) -> None:
    required_experiments = set(BASELINE_PREDICTION_PATHS)
    missing_experiments = required_experiments - set(model_results_df["experiment_id"])
    if missing_experiments:
        raise ValueError(f"Baselines ausentes do historico: {sorted(missing_experiments)}")
    if "threshold_operator" not in model_results_df.columns:
        raise ValueError("model_results.csv sem coluna threshold_operator.")


def _assert_no_forbidden_inputs(read_paths: set[Path]) -> None:
    forbidden_read_paths = {path for path in read_paths if path in FORBIDDEN_INPUT_PATHS}
    if forbidden_read_paths:
        raise ValueError(
            "Etapa 8 nao pode carregar test/external/temporal: "
            f"{sorted(str(path) for path in forbidden_read_paths)}"
        )


def _json_metrics(metrics: dict[str, Any]) -> dict[str, float | int]:
    numeric_keys = [
        "threshold",
        "recall",
        "fnr",
        "precision",
        "f1",
        "accuracy",
        "average_precision",
        "pr_auc",
        "positive_prediction_rate",
    ]
    integer_keys = [
        "tn",
        "fp",
        "fn",
        "tp",
        "predicted_positive",
        "predicted_negative",
    ]
    payload: dict[str, float | int] = {}
    for key in numeric_keys:
        if key in metrics:
            payload[key] = float(metrics[key])
    for key in integer_keys:
        if key in metrics:
            payload[key] = int(metrics[key])
    return payload


if __name__ == "__main__":
    select_recall_thresholds()
