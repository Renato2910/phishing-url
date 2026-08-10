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


def update_model_results(row: dict[str, Any]) -> None:
    MODEL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_row = {column: row.get(column) for column in MODEL_RESULTS_COLUMNS}

    if MODEL_RESULTS_PATH.exists():
        results_df = pd.read_csv(MODEL_RESULTS_PATH)
    else:
        results_df = pd.DataFrame(columns=MODEL_RESULTS_COLUMNS)

    if "experiment_id" not in results_df.columns:
        results_df = pd.DataFrame(columns=MODEL_RESULTS_COLUMNS)

    results_df = results_df[results_df["experiment_id"] != row["experiment_id"]]
    new_row_df = pd.DataFrame([new_row], columns=MODEL_RESULTS_COLUMNS)
    if results_df.empty:
        results_df = new_row_df
    else:
        results_df = pd.concat([results_df, new_row_df], ignore_index=True)
    results_df = results_df[MODEL_RESULTS_COLUMNS]
    results_df.to_csv(MODEL_RESULTS_PATH, index=False)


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
