from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.config import (
    EXTERNAL_DATA_PATH,
    EXTERNAL_EXPERIMENTS_DIR,
    EXTERNAL_LEXICAL_FEATURES_PATH,
    EXTERNAL_METRICS_DIR,
    EXTERNAL_PREDICTIONS_DIR,
    EXTERNAL_TFIDF_FEATURES_PATH,
    EXTERNAL_VALIDATION_RESULTS_PATH,
    FROZEN_THRESHOLDS_PATH,
    GENERALIZATION_SUMMARY_PATH,
    INTERNAL_TEST_VS_EXTERNAL_PATH,
    LEXICAL_DISTRIBUTION_SHIFT_PATH,
    MODEL_RESULTS_PATH,
    OFFICIAL_TEST_RESULTS_PATH,
    THRESHOLD_SELECTION_PATH,
    TRAIN_LEXICAL_FEATURES_PATH,
)
from src.evaluation.evaluate_official_test import (
    BASELINE_OPERATING_POINT,
    EXPERIMENT_CONFIGS,
    THRESHOLD_OPERATOR,
    TUNED_OPERATING_POINT,
    assert_ranking_metrics_equal,
    evaluate_scores_at_threshold,
    official_result_row,
    score_frozen_model,
)
from src.features.lexical_features import LEXICAL_FEATURE_NAMES
from src.training.results_registry import artifact_sha256


EVALUATION_SPLIT = "external"
EVALUATION_DATASET = "LegitPhish"
TRAINING_DATASET = "PhreshPhish"
EXPECTED_EXTERNAL_ROWS = 100870


def evaluate_external_legitphish() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_results_df = pd.read_csv(MODEL_RESULTS_PATH)
    threshold_selection_df = pd.read_csv(THRESHOLD_SELECTION_PATH)
    official_test_df = pd.read_csv(OFFICIAL_TEST_RESULTS_PATH)
    frozen_thresholds = _load_frozen_thresholds()
    frozen_thresholds_fingerprint = artifact_sha256(FROZEN_THRESHOLDS_PATH)
    _validate_frozen_threshold_fingerprint(
        official_test_df=official_test_df,
        frozen_thresholds_fingerprint=frozen_thresholds_fingerprint,
    )

    external_df = pd.read_csv(EXTERNAL_DATA_PATH)
    external_lexical_df = pd.read_csv(EXTERNAL_LEXICAL_FEATURES_PATH)
    train_lexical_df = pd.read_csv(TRAIN_LEXICAL_FEATURES_PATH)
    X_external_tfidf = sparse.load_npz(EXTERNAL_TFIDF_FEATURES_PATH).tocsr()
    _validate_external_inputs(external_df, external_lexical_df, X_external_tfidf)

    EXTERNAL_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    external_rows: list[dict[str, Any]] = []
    internal_vs_external_rows: list[dict[str, Any]] = []
    generalization_rows: list[dict[str, Any]] = []
    y_external = external_df["label"].astype(int).to_numpy()
    dataset_summary = external_dataset_summary(external_df)

    for experiment_id, config in EXPERIMENT_CONFIGS.items():
        metadata = _baseline_metadata(model_results_df, experiment_id)
        threshold_row = _threshold_metadata(threshold_selection_df, experiment_id)
        frozen = frozen_thresholds[experiment_id]
        _validate_frozen_metadata(experiment_id, frozen, metadata)
        model_path = Path(config["model_path"])
        model_fingerprint = _validate_model_fingerprint(
            experiment_id=experiment_id,
            model_path=model_path,
            metadata=metadata,
        )

        model = joblib.load(model_path)
        X_external = (
            external_lexical_df[LEXICAL_FEATURE_NAMES]
            if config["representation"] == "lexical"
            else X_external_tfidf
        )
        scores, inference_time_seconds = score_frozen_model(
            model=model,
            X_test=X_external,
            score_method=config["score_method"],
        )
        if str(metadata["score_type"]) == "probability":
            _validate_probability_scores(scores)

        baseline_threshold = float(frozen["baseline_threshold"])
        selected_threshold = float(frozen["selected_threshold"])
        baseline_metrics = evaluate_scores_at_threshold(
            y_external,
            scores,
            baseline_threshold,
        )
        tuned_metrics = evaluate_scores_at_threshold(
            y_external,
            scores,
            selected_threshold,
        )
        assert_ranking_metrics_equal(baseline_metrics, tuned_metrics)

        external_rows.append(
            external_result_row(
                experiment_id=experiment_id,
                metadata=metadata,
                operating_point=BASELINE_OPERATING_POINT,
                threshold=baseline_threshold,
                threshold_source="fixed_baseline",
                target_recall=float(frozen["target_recall"]),
                metrics=baseline_metrics,
                inference_time_seconds=inference_time_seconds,
                model_fingerprint=model_fingerprint,
                frozen_thresholds_fingerprint=frozen_thresholds_fingerprint,
            )
        )
        external_rows.append(
            external_result_row(
                experiment_id=experiment_id,
                metadata=metadata,
                operating_point=TUNED_OPERATING_POINT,
                threshold=selected_threshold,
                threshold_source="validation_phreshphish",
                target_recall=float(frozen["target_recall"]),
                metrics=tuned_metrics,
                inference_time_seconds=inference_time_seconds,
                model_fingerprint=model_fingerprint,
                frozen_thresholds_fingerprint=frozen_thresholds_fingerprint,
            )
        )

        prediction_path = (
            EXTERNAL_PREDICTIONS_DIR
            / f"{_short_experiment_name(experiment_id)}_external_legitphish.csv"
        )
        save_external_predictions(
            output_path=prediction_path,
            external_df=external_df,
            scores=scores,
            baseline_threshold=baseline_threshold,
            selected_threshold=selected_threshold,
        )
        internal_vs_external = internal_test_vs_external_row(
            official_test_df=official_test_df,
            external_metadata=metadata,
            experiment_id=experiment_id,
            threshold=float(threshold_row["selected_threshold"]),
            external_metrics=tuned_metrics,
        )
        internal_vs_external_rows.append(internal_vs_external)
        generalization = generalization_summary_row(
            threshold_row=threshold_row,
            official_test_df=official_test_df,
            metadata=metadata,
            experiment_id=experiment_id,
            external_metrics=tuned_metrics,
        )
        generalization_rows.append(generalization)
        save_external_experiment_json(
            output_path=EXTERNAL_EXPERIMENTS_DIR
            / f"{_short_experiment_name(experiment_id)}_external.json",
            experiment_id=experiment_id,
            metadata=metadata,
            model_fingerprint=model_fingerprint,
            frozen_thresholds_fingerprint=frozen_thresholds_fingerprint,
            baseline_metrics=baseline_metrics,
            tuned_metrics=tuned_metrics,
            threshold_row=threshold_row,
            baseline_threshold=baseline_threshold,
            selected_threshold=selected_threshold,
            internal_vs_external=internal_vs_external,
            generalization=generalization,
            prediction_path=prediction_path,
            inference_time_seconds=inference_time_seconds,
            dataset_summary=dataset_summary,
        )

    external_results_df = pd.DataFrame(external_rows)
    internal_vs_external_df = pd.DataFrame(internal_vs_external_rows)
    generalization_df = pd.DataFrame(generalization_rows)
    distribution_shift_df = lexical_distribution_shift(
        train_lexical_df=train_lexical_df,
        external_lexical_df=external_lexical_df,
    )

    external_results_df.to_csv(EXTERNAL_VALIDATION_RESULTS_PATH, index=False)
    internal_vs_external_df.to_csv(INTERNAL_TEST_VS_EXTERNAL_PATH, index=False)
    generalization_df.to_csv(GENERALIZATION_SUMMARY_PATH, index=False)
    distribution_shift_df.to_csv(LEXICAL_DISTRIBUTION_SHIFT_PATH, index=False)
    print(
        f"external_legitphish: resultados={len(external_results_df)} "
        f"arquivo={EXTERNAL_VALIDATION_RESULTS_PATH}"
    )
    return external_results_df, internal_vs_external_df, generalization_df


def external_result_row(
    experiment_id: str,
    metadata: pd.Series,
    operating_point: str,
    threshold: float,
    threshold_source: str,
    target_recall: float,
    metrics: dict[str, Any],
    inference_time_seconds: float,
    model_fingerprint: str,
    frozen_thresholds_fingerprint: str,
) -> dict[str, Any]:
    row = official_result_row(
        experiment_id=experiment_id,
        metadata=metadata,
        operating_point=operating_point,
        threshold=threshold,
        threshold_source=threshold_source,
        target_recall=target_recall,
        metrics=metrics,
        inference_time_seconds=inference_time_seconds,
        model_fingerprint=model_fingerprint,
        frozen_thresholds_fingerprint=frozen_thresholds_fingerprint,
    )
    row["evaluation_split"] = EVALUATION_SPLIT
    row["evaluation_dataset"] = EVALUATION_DATASET
    return row


def save_external_predictions(
    output_path: Path,
    external_df: pd.DataFrame,
    scores,
    baseline_threshold: float,
    selected_threshold: float,
) -> Path:
    score_array = np.asarray(scores, dtype=float)
    prediction_df = pd.DataFrame(
        {
            "row_id": range(len(external_df)),
            "url": external_df["url"].tolist(),
            "label": external_df["label"].astype(int).tolist(),
            "score": score_array,
            "baseline_prediction": (score_array >= baseline_threshold).astype(int),
            "tuned_prediction": (score_array >= selected_threshold).astype(int),
            "baseline_threshold": float(baseline_threshold),
            "selected_threshold": float(selected_threshold),
        }
    )
    _validate_external_prediction_alignment(prediction_df, external_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_df.to_csv(output_path, index=False)
    return output_path


def internal_test_vs_external_row(
    official_test_df: pd.DataFrame,
    external_metadata: pd.Series,
    experiment_id: str,
    threshold: float,
    external_metrics: dict[str, Any],
) -> dict[str, Any]:
    test_row = _official_tuned_row(official_test_df, experiment_id)
    return {
        "model": str(external_metadata["model"]),
        "representation": str(external_metadata["representation"]),
        "source_experiment": experiment_id,
        "threshold": float(threshold),
        "internal_test_recall": float(test_row["recall"]),
        "external_recall": float(external_metrics["recall"]),
        "recall_delta": float(external_metrics["recall"] - test_row["recall"]),
        "internal_test_fnr": float(test_row["fnr"]),
        "external_fnr": float(external_metrics["fnr"]),
        "fnr_delta": float(external_metrics["fnr"] - test_row["fnr"]),
        "internal_test_precision": float(test_row["precision"]),
        "external_precision": float(external_metrics["precision"]),
        "precision_delta": float(external_metrics["precision"] - test_row["precision"]),
        "internal_test_f1": float(test_row["f1"]),
        "external_f1": float(external_metrics["f1"]),
        "internal_test_pr_auc": float(test_row["pr_auc"]),
        "external_pr_auc": float(external_metrics["pr_auc"]),
        "pr_auc_delta": float(external_metrics["pr_auc"] - test_row["pr_auc"]),
    }


def generalization_summary_row(
    threshold_row: pd.Series,
    official_test_df: pd.DataFrame,
    metadata: pd.Series,
    experiment_id: str,
    external_metrics: dict[str, Any],
) -> dict[str, Any]:
    test_row = _official_tuned_row(official_test_df, experiment_id)
    return {
        "model": str(metadata["model"]),
        "representation": str(metadata["representation"]),
        "source_experiment": experiment_id,
        "threshold": float(threshold_row["selected_threshold"]),
        "validation_recall": float(threshold_row["selected_recall"]),
        "test_recall": float(test_row["recall"]),
        "external_recall": float(external_metrics["recall"]),
        "validation_precision": float(threshold_row["selected_precision"]),
        "test_precision": float(test_row["precision"]),
        "external_precision": float(external_metrics["precision"]),
        "test_pr_auc": float(test_row["pr_auc"]),
        "external_pr_auc": float(external_metrics["pr_auc"]),
        "target_recall_maintained_external": bool(external_metrics["recall"] >= 0.95),
    }


def lexical_distribution_shift(
    train_lexical_df: pd.DataFrame,
    external_lexical_df: pd.DataFrame,
) -> pd.DataFrame:
    if _lexical_feature_columns(train_lexical_df) != LEXICAL_FEATURE_NAMES:
        raise ValueError("Features lexicais de treino fora da ordem esperada.")
    if _lexical_feature_columns(external_lexical_df) != LEXICAL_FEATURE_NAMES:
        raise ValueError("Features lexicais externas fora da ordem esperada.")

    rows = []
    for feature_name in LEXICAL_FEATURE_NAMES:
        train_values = train_lexical_df[feature_name].astype(float)
        external_values = external_lexical_df[feature_name].astype(float)
        train_mean = float(train_values.mean())
        external_mean = float(external_values.mean())
        rows.append(
            {
                "feature": feature_name,
                "train_mean": train_mean,
                "external_mean": external_mean,
                "mean_delta": float(external_mean - train_mean),
                "train_median": float(train_values.median()),
                "external_median": float(external_values.median()),
                "train_std": float(train_values.std(ddof=0)),
                "external_std": float(external_values.std(ddof=0)),
            }
        )
    return pd.DataFrame(rows)


def external_dataset_summary(external_df: pd.DataFrame) -> dict[str, Any]:
    counts = external_df["label"].astype(int).value_counts().to_dict()
    legitimate_rows = int(counts.get(0, 0))
    phishing_rows = int(counts.get(1, 0))
    total_rows = int(len(external_df))
    return {
        "total_rows": total_rows,
        "legitimate_rows": legitimate_rows,
        "phishing_rows": phishing_rows,
        "class_ratio": {
            "legitimate": float(legitimate_rows / total_rows) if total_rows else 0.0,
            "phishing": float(phishing_rows / total_rows) if total_rows else 0.0,
        },
    }


def save_external_experiment_json(
    output_path: Path,
    experiment_id: str,
    metadata: pd.Series,
    model_fingerprint: str,
    frozen_thresholds_fingerprint: str,
    baseline_metrics: dict[str, Any],
    tuned_metrics: dict[str, Any],
    threshold_row: pd.Series,
    baseline_threshold: float,
    selected_threshold: float,
    internal_vs_external: dict[str, Any],
    generalization: dict[str, Any],
    prediction_path: Path,
    inference_time_seconds: float,
    dataset_summary: dict[str, Any],
) -> None:
    payload = {
        "source_experiment": experiment_id,
        "training_dataset": TRAINING_DATASET,
        "evaluation_dataset": EVALUATION_DATASET,
        "evaluation_split": EVALUATION_SPLIT,
        "model_fingerprint": model_fingerprint,
        "frozen_thresholds_fingerprint": frozen_thresholds_fingerprint,
        "score_type": str(metadata["score_type"]),
        "baseline": {
            "threshold": float(baseline_threshold),
            "threshold_operator": THRESHOLD_OPERATOR,
            "metrics": _metric_row(baseline_metrics),
        },
        "recall95_tuned": {
            "threshold": float(selected_threshold),
            "threshold_operator": THRESHOLD_OPERATOR,
            "metrics": _metric_row(tuned_metrics),
            "target_recall_maintained_external": bool(tuned_metrics["recall"] >= 0.95),
        },
        "threshold_selection": {
            "dataset": TRAINING_DATASET,
            "split": "validation",
            "target_recall": float(threshold_row["target_recall"]),
            "selected_threshold": float(selected_threshold),
        },
        "generalization": {
            "internal_test_vs_external": internal_vs_external,
            "validation_test_external": generalization,
        },
        "dataset_summary": dataset_summary,
        "artifacts": {"predictions_path": str(prediction_path)},
        "timing": {"inference_time_seconds": float(inference_time_seconds)},
        "validation_passed": True,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, ensure_ascii=False)


def _load_frozen_thresholds(path: Path = FROZEN_THRESHOLDS_PATH) -> dict[str, dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _validate_frozen_threshold_fingerprint(
    official_test_df: pd.DataFrame,
    frozen_thresholds_fingerprint: str,
) -> None:
    recorded = set(official_test_df["frozen_thresholds_fingerprint"].astype(str))
    if recorded != {frozen_thresholds_fingerprint}:
        raise ValueError("Fingerprint de frozen_thresholds diverge da Etapa 9.")


def _validate_model_fingerprint(
    experiment_id: str,
    model_path: Path,
    metadata: pd.Series,
) -> str:
    model_fingerprint = artifact_sha256(model_path)
    if model_fingerprint != str(metadata["model_fingerprint"]):
        raise ValueError(f"Fingerprint divergente para {experiment_id}.")
    return model_fingerprint


def _validate_external_inputs(
    external_df: pd.DataFrame,
    external_lexical_df: pd.DataFrame,
    X_external_tfidf,
) -> None:
    if len(external_df) != EXPECTED_EXTERNAL_ROWS:
        raise ValueError(
            f"external_legitphish deveria ter {EXPECTED_EXTERNAL_ROWS} linhas, "
            f"tem {len(external_df)}."
        )
    if set(external_df["label"].astype(int).unique().tolist()) != {0, 1}:
        raise ValueError("LegitPhish externo deve conter as classes 0 e 1.")
    if len(external_lexical_df) != len(external_df):
        raise ValueError("Features lexicais externas desalinhadas em quantidade.")
    if _lexical_feature_columns(external_lexical_df) != LEXICAL_FEATURE_NAMES:
        raise ValueError("Features lexicais externas fora da ordem oficial.")
    if external_lexical_df[LEXICAL_FEATURE_NAMES].shape != (len(external_df), 34):
        raise ValueError("Features lexicais externas nao possuem 34 colunas.")
    for column in ["url", "label", "source", "collected_at"]:
        left = external_lexical_df[column].fillna("<NA>").astype(str).tolist()
        right = external_df[column].fillna("<NA>").astype(str).tolist()
        if left != right:
            raise ValueError(f"Features externas desalinhadas na coluna {column}.")
    if not sparse.issparse(X_external_tfidf):
        raise ValueError("TF-IDF externo deve permanecer esparso.")
    if X_external_tfidf.shape != (len(external_df), 100000):
        raise ValueError(f"TF-IDF externo possui shape inesperado: {X_external_tfidf.shape}")


def _validate_probability_scores(scores) -> None:
    score_array = np.asarray(scores, dtype=float)
    if ((score_array < 0.0) | (score_array > 1.0)).any():
        raise ValueError("Scores probabilisticos fora do intervalo [0, 1].")


def _lexical_feature_columns(df: pd.DataFrame) -> list[str]:
    metadata_columns = ["url", "label", "source", "collected_at"]
    expected_columns = metadata_columns + LEXICAL_FEATURE_NAMES
    if df.columns.tolist()[: len(expected_columns)] != expected_columns:
        return []
    return df.columns.tolist()[len(metadata_columns) : len(expected_columns)]


def _validate_external_prediction_alignment(
    prediction_df: pd.DataFrame,
    external_df: pd.DataFrame,
) -> None:
    if len(prediction_df) != len(external_df):
        raise ValueError("Predictions externas possuem numero de linhas incorreto.")
    if prediction_df["row_id"].tolist() != list(range(len(external_df))):
        raise ValueError("row_id externo desalinhado.")
    if prediction_df["url"].tolist() != external_df["url"].tolist():
        raise ValueError("URLs externas desalinhadas.")
    if prediction_df["label"].astype(int).tolist() != external_df["label"].astype(int).tolist():
        raise ValueError("Labels externos desalinhados.")


def _baseline_metadata(model_results_df: pd.DataFrame, experiment_id: str) -> pd.Series:
    rows = model_results_df[model_results_df["experiment_id"] == experiment_id]
    if len(rows) != 1:
        raise ValueError(f"Baseline ausente ou duplicado: {experiment_id}")
    return rows.iloc[0]


def _threshold_metadata(
    threshold_selection_df: pd.DataFrame,
    experiment_id: str,
) -> pd.Series:
    rows = threshold_selection_df[
        threshold_selection_df["source_baseline_experiment"] == experiment_id
    ]
    if len(rows) != 1:
        raise ValueError(f"Threshold ausente ou duplicado: {experiment_id}")
    return rows.iloc[0]


def _validate_frozen_metadata(
    experiment_id: str,
    frozen: dict[str, Any],
    metadata: pd.Series,
) -> None:
    if frozen["experiment_id"] != experiment_id:
        raise ValueError(f"Threshold congelado com id incorreto: {experiment_id}")
    if frozen["model_fingerprint"] != str(metadata["model_fingerprint"]):
        raise ValueError(f"Fingerprint congelado diverge do historico: {experiment_id}")
    if frozen["threshold_operator"] != THRESHOLD_OPERATOR:
        raise ValueError(f"Operador de threshold invalido: {experiment_id}")
    if frozen["selection_split"] != "validation":
        raise ValueError(f"Threshold nao veio da validacao: {experiment_id}")


def _official_tuned_row(official_test_df: pd.DataFrame, experiment_id: str) -> pd.Series:
    rows = official_test_df[
        (official_test_df["experiment_id"] == experiment_id)
        & (official_test_df["operating_point"] == TUNED_OPERATING_POINT)
    ]
    if len(rows) != 1:
        raise ValueError(f"Resultado tuned de teste ausente: {experiment_id}")
    return rows.iloc[0]


def _short_experiment_name(experiment_id: str) -> str:
    return experiment_id.removesuffix("_baseline")


def _metric_row(metrics: dict[str, Any]) -> dict[str, float | int]:
    return {
        "recall": float(metrics["recall"]),
        "fnr": float(metrics["fnr"]),
        "precision": float(metrics["precision"]),
        "f1": float(metrics["f1"]),
        "accuracy": float(metrics["accuracy"]),
        "average_precision": float(metrics["average_precision"]),
        "pr_auc": float(metrics["pr_auc"]),
        "tn": int(metrics["tn"]),
        "fp": int(metrics["fp"]),
        "fn": int(metrics["fn"]),
        "tp": int(metrics["tp"]),
        "predicted_positive": int(metrics["predicted_positive"]),
        "predicted_negative": int(metrics["predicted_negative"]),
        "positive_prediction_rate": float(metrics["positive_prediction_rate"]),
    }


if __name__ == "__main__":
    evaluate_external_legitphish()
