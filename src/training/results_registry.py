from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    EXPERIMENT_METRICS_DIR,
    MODEL_RESULTS_PATH,
    PREDICTIONS_REPORTS_DIR,
)


MODEL_RESULTS_COLUMNS = [
    "experiment_id",
    "model",
    "representation",
    "train_split",
    "evaluation_split",
    "threshold",
    "threshold_operator",
    "score_type",
    "random_state",
    "train_rows",
    "evaluation_rows",
    "feature_count",
    "recall",
    "fnr",
    "precision",
    "f1",
    "accuracy",
    "average_precision",
    "pr_auc",
    "tn",
    "fp",
    "fn",
    "tp",
    "train_time_seconds",
    "inference_time_seconds",
    "model_path",
    "model_fingerprint",
    "created_at",
]


DEFAULT_SCORE_TYPES_BY_MODEL = {
    "LogisticRegression": "probability",
    "LinearSVC": "decision_function",
    "RandomForestClassifier": "probability",
    "XGBClassifier": "probability",
}

DEFAULT_SCORE_TYPES_BY_EXPERIMENT_PREFIX = {
    "logreg_": "probability",
    "linear_svm_": "decision_function",
    "random_forest_": "probability",
    "xgboost_": "probability",
}

DEFAULT_THRESHOLD_OPERATOR = ">="


def artifact_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_experiment_json(experiment_id: str, payload: dict[str, Any]) -> Path:
    EXPERIMENT_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = EXPERIMENT_METRICS_DIR / f"{experiment_id}.json"
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, ensure_ascii=False)
    return output_path


def backfill_score_type_in_experiment_jsons() -> None:
    if not EXPERIMENT_METRICS_DIR.exists():
        return

    for json_path in EXPERIMENT_METRICS_DIR.glob("*.json"):
        with open(json_path, "r", encoding="utf-8") as file:
            payload = json.load(file)

        updated = False
        if not payload.get("score_type"):
            score_type = _infer_score_type(
                experiment_id=payload.get("experiment_id", json_path.stem),
                model=payload.get("model"),
            )
            if score_type is not None:
                payload["score_type"] = score_type
                updated = True

        if not payload.get("threshold_operator"):
            payload["threshold_operator"] = DEFAULT_THRESHOLD_OPERATOR
            updated = True

        if updated:
            with open(json_path, "w", encoding="utf-8") as file:
                json.dump(payload, file, indent=4, ensure_ascii=False)


def update_model_results(row: dict[str, Any]) -> None:
    MODEL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_row = {column: row.get(column) for column in MODEL_RESULTS_COLUMNS}

    if MODEL_RESULTS_PATH.exists():
        results_df = pd.read_csv(MODEL_RESULTS_PATH)
    else:
        results_df = pd.DataFrame(columns=MODEL_RESULTS_COLUMNS)

    if "experiment_id" not in results_df.columns:
        results_df = pd.DataFrame(columns=MODEL_RESULTS_COLUMNS)

    results_df = _normalize_model_results_columns(results_df)

    results_df = results_df[results_df["experiment_id"] != row["experiment_id"]]
    new_row_df = pd.DataFrame([new_row], columns=MODEL_RESULTS_COLUMNS)
    if results_df.empty:
        results_df = new_row_df
    else:
        results_df = pd.concat([results_df, new_row_df], ignore_index=True)
    results_df = results_df[MODEL_RESULTS_COLUMNS]
    results_df.to_csv(MODEL_RESULTS_PATH, index=False)


def _normalize_model_results_columns(results_df: pd.DataFrame) -> pd.DataFrame:
    normalized_df = results_df.copy()

    if "score_type" not in normalized_df.columns:
        normalized_df["score_type"] = pd.NA
    if "threshold_operator" not in normalized_df.columns:
        normalized_df["threshold_operator"] = pd.NA

    for column in MODEL_RESULTS_COLUMNS:
        if column not in normalized_df.columns:
            normalized_df[column] = pd.NA

    missing_score_type = normalized_df["score_type"].isna() | (
        normalized_df["score_type"].astype(str).str.strip() == ""
    )
    for index, result_row in normalized_df[missing_score_type].iterrows():
        normalized_df.at[index, "score_type"] = _infer_score_type(
            experiment_id=str(result_row.get("experiment_id", "")),
            model=result_row.get("model"),
        )

    missing_threshold_operator = normalized_df["threshold_operator"].isna() | (
        normalized_df["threshold_operator"].astype(str).str.strip() == ""
    )
    normalized_df.loc[
        missing_threshold_operator,
        "threshold_operator",
    ] = DEFAULT_THRESHOLD_OPERATOR

    return normalized_df[MODEL_RESULTS_COLUMNS]


def _infer_score_type(experiment_id: str, model: Any) -> str | None:
    model_score_type = DEFAULT_SCORE_TYPES_BY_MODEL.get(str(model))
    if model_score_type is not None:
        return model_score_type

    for prefix, score_type in DEFAULT_SCORE_TYPES_BY_EXPERIMENT_PREFIX.items():
        if experiment_id.startswith(prefix):
            return score_type

    return None


def save_predictions(
    output_path: Path,
    validation_df: pd.DataFrame,
    scores,
    predictions,
) -> Path:
    PREDICTIONS_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    prediction_df = pd.DataFrame(
        {
            "row_id": range(len(validation_df)),
            "url": validation_df["url"].tolist(),
            "label": validation_df["label"].astype(int).tolist(),
            "score": scores,
            "prediction": predictions.astype(int),
        }
    )
    _validate_prediction_alignment(prediction_df, validation_df)
    prediction_df.to_csv(output_path, index=False)
    return output_path


def _validate_prediction_alignment(
    prediction_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> None:
    if len(prediction_df) != len(validation_df):
        raise ValueError("Quantidade de predictions difere da validacao.")

    expected_row_ids = list(range(len(validation_df)))
    if prediction_df["row_id"].tolist() != expected_row_ids:
        raise ValueError("row_id das predictions nao esta alinhado com validation.csv.")

    if prediction_df["url"].tolist() != validation_df["url"].tolist():
        raise ValueError("URLs das predictions nao estao alinhadas com validation.csv.")

    validation_labels = validation_df["label"].astype(int).tolist()
    if prediction_df["label"].astype(int).tolist() != validation_labels:
        raise ValueError("Labels das predictions nao estao alinhados com validation.csv.")
