from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.config import (
    FROZEN_THRESHOLDS_PATH,
    LINEAR_SVM_LEXICAL_MODEL_PATH,
    LINEAR_SVM_TFIDF_MODEL_PATH,
    LOGREG_LEXICAL_MODEL_PATH,
    LOGREG_TFIDF_MODEL_PATH,
    MODEL_RESULTS_PATH,
    OFFICIAL_TEST_RESULTS_PATH,
    RANDOM_FOREST_LEXICAL_MODEL_PATH,
    TEST_DATA_PATH,
    TEST_EXPERIMENTS_DIR,
    TEST_LEXICAL_FEATURES_PATH,
    TEST_METRICS_DIR,
    TEST_PREDICTIONS_DIR,
    TEST_TFIDF_FEATURES_PATH,
    THRESHOLD_SELECTION_PATH,
    VALIDATION_VS_TEST_PATH,
    XGBOOST_LEXICAL_MODEL_PATH,
)
from src.evaluation import compute_binary_classification_metrics
from src.features.lexical_features import LEXICAL_FEATURE_NAMES
from src.training.results_registry import artifact_sha256


THRESHOLD_OPERATOR = ">="
EVALUATION_SPLIT = "test"
TUNED_OPERATING_POINT = "recall95_tuned"
BASELINE_OPERATING_POINT = "baseline"

EXPERIMENT_CONFIGS = {
    "logreg_lexical_baseline": {
        "json_name": "logreg_lexical_test.json",
        "prediction_name": "logreg_lexical_test.csv",
        "model_path": LOGREG_LEXICAL_MODEL_PATH,
        "representation": "lexical",
        "score_method": "predict_proba",
    },
    "logreg_tfidf_baseline": {
        "json_name": "logreg_tfidf_test.json",
        "prediction_name": "logreg_tfidf_test.csv",
        "model_path": LOGREG_TFIDF_MODEL_PATH,
        "representation": "tfidf",
        "score_method": "predict_proba",
    },
    "linear_svm_lexical_baseline": {
        "json_name": "linear_svm_lexical_test.json",
        "prediction_name": "linear_svm_lexical_test.csv",
        "model_path": LINEAR_SVM_LEXICAL_MODEL_PATH,
        "representation": "lexical",
        "score_method": "decision_function",
    },
    "linear_svm_tfidf_baseline": {
        "json_name": "linear_svm_tfidf_test.json",
        "prediction_name": "linear_svm_tfidf_test.csv",
        "model_path": LINEAR_SVM_TFIDF_MODEL_PATH,
        "representation": "tfidf",
        "score_method": "decision_function",
    },
    "random_forest_lexical_baseline": {
        "json_name": "random_forest_lexical_test.json",
        "prediction_name": "random_forest_lexical_test.csv",
        "model_path": RANDOM_FOREST_LEXICAL_MODEL_PATH,
        "representation": "lexical",
        "score_method": "predict_proba",
    },
    "xgboost_lexical_baseline": {
        "json_name": "xgboost_lexical_test.json",
        "prediction_name": "xgboost_lexical_test.csv",
        "model_path": XGBOOST_LEXICAL_MODEL_PATH,
        "representation": "lexical",
        "score_method": "predict_proba",
    },
}


def evaluate_official_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    model_results_df = pd.read_csv(MODEL_RESULTS_PATH)
    threshold_selection_df = pd.read_csv(THRESHOLD_SELECTION_PATH)
    frozen_thresholds = create_frozen_thresholds(
        threshold_selection_df=threshold_selection_df,
        model_results_df=model_results_df,
        output_path=FROZEN_THRESHOLDS_PATH,
    )
    frozen_thresholds_fingerprint = artifact_sha256(FROZEN_THRESHOLDS_PATH)

    test_df = pd.read_csv(TEST_DATA_PATH)
    lexical_df = pd.read_csv(TEST_LEXICAL_FEATURES_PATH)
    X_tfidf_test = sparse.load_npz(TEST_TFIDF_FEATURES_PATH).tocsr()
    _validate_test_inputs(test_df, lexical_df, X_tfidf_test)

    TEST_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    official_rows: list[dict[str, Any]] = []
    validation_vs_test_rows: list[dict[str, Any]] = []
    y_test = test_df["label"].astype(int).to_numpy()
    for experiment_id, config in EXPERIMENT_CONFIGS.items():
        metadata = _baseline_metadata(model_results_df, experiment_id)
        frozen = frozen_thresholds[experiment_id]
        _validate_frozen_metadata(experiment_id, frozen, metadata)
        model_path = Path(config["model_path"])
        model_fingerprint = artifact_sha256(model_path)
        if model_fingerprint != str(metadata["model_fingerprint"]):
            raise ValueError(f"Fingerprint divergente para {experiment_id}.")

        model = joblib.load(model_path)
        X_test = lexical_df[LEXICAL_FEATURE_NAMES] if config["representation"] == "lexical" else X_tfidf_test
        scores, inference_time_seconds = score_frozen_model(
            model=model,
            X_test=X_test,
            score_method=config["score_method"],
        )
        if str(metadata["score_type"]) == "probability":
            _validate_probability_scores(scores)

        baseline_threshold = float(frozen["baseline_threshold"])
        selected_threshold = float(frozen["selected_threshold"])
        baseline_metrics = evaluate_scores_at_threshold(y_test, scores, baseline_threshold)
        tuned_metrics = evaluate_scores_at_threshold(y_test, scores, selected_threshold)
        assert_ranking_metrics_equal(baseline_metrics, tuned_metrics)

        official_rows.append(
            official_result_row(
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
        official_rows.append(
            official_result_row(
                experiment_id=experiment_id,
                metadata=metadata,
                operating_point=TUNED_OPERATING_POINT,
                threshold=selected_threshold,
                threshold_source="validation",
                target_recall=float(frozen["target_recall"]),
                metrics=tuned_metrics,
                inference_time_seconds=inference_time_seconds,
                model_fingerprint=model_fingerprint,
                frozen_thresholds_fingerprint=frozen_thresholds_fingerprint,
            )
        )

        predictions_path = TEST_PREDICTIONS_DIR / str(config["prediction_name"])
        save_test_predictions(
            output_path=predictions_path,
            test_df=test_df,
            scores=scores,
            baseline_threshold=baseline_threshold,
            selected_threshold=selected_threshold,
        )
        validation_comparison = validation_vs_test_row(
            threshold_row=_threshold_metadata(threshold_selection_df, experiment_id),
            metadata=metadata,
            test_metrics=tuned_metrics,
        )
        validation_vs_test_rows.append(validation_comparison)
        save_experiment_json(
            output_path=TEST_EXPERIMENTS_DIR / str(config["json_name"]),
            experiment_id=experiment_id,
            metadata=metadata,
            model_fingerprint=model_fingerprint,
            frozen_thresholds_fingerprint=frozen_thresholds_fingerprint,
            baseline_metrics=baseline_metrics,
            tuned_metrics=tuned_metrics,
            threshold_row=_threshold_metadata(threshold_selection_df, experiment_id),
            validation_comparison=validation_comparison,
            predictions_path=predictions_path,
            inference_time_seconds=inference_time_seconds,
        )

    official_df = pd.DataFrame(official_rows)
    validation_vs_test_df = pd.DataFrame(validation_vs_test_rows)
    official_df.to_csv(OFFICIAL_TEST_RESULTS_PATH, index=False)
    validation_vs_test_df.to_csv(VALIDATION_VS_TEST_PATH, index=False)
    print(
        f"official_test: resultados={len(official_df)} "
        f"arquivo={OFFICIAL_TEST_RESULTS_PATH}"
    )
    return official_df, validation_vs_test_df


def create_frozen_thresholds(
    threshold_selection_df: pd.DataFrame,
    model_results_df: pd.DataFrame,
    output_path: Path,
) -> dict[str, dict[str, Any]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frozen: dict[str, dict[str, Any]] = {}
    for experiment_id in EXPERIMENT_CONFIGS:
        threshold_row = _threshold_metadata(threshold_selection_df, experiment_id)
        metadata = _baseline_metadata(model_results_df, experiment_id)
        frozen[experiment_id] = {
            "experiment_id": experiment_id,
            "model_fingerprint": str(metadata["model_fingerprint"]),
            "score_type": str(threshold_row["score_type"]),
            "baseline_threshold": float(threshold_row["baseline_threshold"]),
            "selected_threshold": float(threshold_row["selected_threshold"]),
            "threshold_operator": THRESHOLD_OPERATOR,
            "selection_split": "validation",
            "target_recall": float(threshold_row["target_recall"]),
        }

    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as file:
            existing_frozen = json.load(file)
        if existing_frozen != frozen:
            raise ValueError("frozen_thresholds.json existente diverge dos thresholds atuais.")
        return existing_frozen

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(frozen, file, indent=4, ensure_ascii=False)
    return frozen


def score_frozen_model(model, X_test, score_method: str) -> tuple[np.ndarray, float]:
    start_time = time.perf_counter()
    if score_method == "decision_function":
        scores = np.asarray(model.decision_function(X_test), dtype=float)
    elif score_method == "predict_proba":
        phishing_index = phishing_probability_index(model.classes_)
        scores = np.asarray(model.predict_proba(X_test)[:, phishing_index], dtype=float)
    else:
        raise ValueError(f"Metodo de score desconhecido: {score_method}")
    inference_time_seconds = time.perf_counter() - start_time
    if scores.ndim != 1:
        raise ValueError("Scores oficiais devem ser unidimensionais.")
    if not np.isfinite(scores).all():
        raise ValueError("Scores oficiais possuem valores nao finitos.")
    return scores, inference_time_seconds


def evaluate_scores_at_threshold(y_true, scores, threshold: float) -> dict[str, Any]:
    score_array = np.asarray(scores, dtype=float)
    predictions = (score_array >= threshold).astype(int)
    metrics, confusion, _ = compute_binary_classification_metrics(
        y_true=y_true,
        scores=score_array,
        predictions=predictions,
    )
    predicted_positive = int(predictions.sum())
    predicted_negative = int(len(predictions) - predicted_positive)
    return {
        **metrics,
        **confusion,
        "predicted_positive": predicted_positive,
        "predicted_negative": predicted_negative,
        "positive_prediction_rate": (
            float(predicted_positive / len(predictions)) if len(predictions) else 0.0
        ),
    }


def official_result_row(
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
    return {
        "experiment_id": experiment_id,
        "model": str(metadata["model"]),
        "representation": str(metadata["representation"]),
        "operating_point": operating_point,
        "score_type": str(metadata["score_type"]),
        "threshold": float(threshold),
        "threshold_operator": THRESHOLD_OPERATOR,
        "threshold_source": threshold_source,
        "target_recall": float(target_recall),
        **_metric_row(metrics),
        "evaluation_split": EVALUATION_SPLIT,
        "inference_time_seconds": float(inference_time_seconds),
        "model_fingerprint": model_fingerprint,
        "frozen_thresholds_fingerprint": frozen_thresholds_fingerprint,
    }


def save_test_predictions(
    output_path: Path,
    test_df: pd.DataFrame,
    scores,
    baseline_threshold: float,
    selected_threshold: float,
) -> Path:
    score_array = np.asarray(scores, dtype=float)
    output_df = pd.DataFrame(
        {
            "row_id": range(len(test_df)),
            "url": test_df["url"].tolist(),
            "label": test_df["label"].astype(int).tolist(),
            "score": score_array,
            "baseline_prediction": (score_array >= baseline_threshold).astype(int),
            "tuned_prediction": (score_array >= selected_threshold).astype(int),
            "baseline_threshold": float(baseline_threshold),
            "selected_threshold": float(selected_threshold),
        }
    )
    _validate_test_prediction_alignment(output_df, test_df)
    output_df.to_csv(output_path, index=False)
    return output_path


def save_experiment_json(
    output_path: Path,
    experiment_id: str,
    metadata: pd.Series,
    model_fingerprint: str,
    frozen_thresholds_fingerprint: str,
    baseline_metrics: dict[str, Any],
    tuned_metrics: dict[str, Any],
    threshold_row: pd.Series,
    validation_comparison: dict[str, Any],
    predictions_path: Path,
    inference_time_seconds: float,
) -> None:
    payload = {
        "source_experiment": experiment_id,
        "evaluation_split": EVALUATION_SPLIT,
        "model_fingerprint": model_fingerprint,
        "frozen_thresholds_fingerprint": frozen_thresholds_fingerprint,
        "score_type": str(metadata["score_type"]),
        "baseline": {
            "threshold": float(threshold_row["baseline_threshold"]),
            "threshold_operator": THRESHOLD_OPERATOR,
            "metrics": _metric_row(baseline_metrics),
        },
        "recall95_tuned": {
            "threshold": float(threshold_row["selected_threshold"]),
            "threshold_operator": THRESHOLD_OPERATOR,
            "metrics": _metric_row(tuned_metrics),
            "target_recall_maintained_on_test": bool(tuned_metrics["recall"] >= 0.95),
        },
        "threshold_selection": {
            "source": "validation",
            "target_recall": float(threshold_row["target_recall"]),
            "selected_threshold": float(threshold_row["selected_threshold"]),
        },
        "validation_comparison": validation_comparison,
        "artifacts": {
            "predictions_path": str(predictions_path),
        },
        "timing": {
            "inference_time_seconds": float(inference_time_seconds),
        },
        "validation_passed": True,
    }
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, ensure_ascii=False)


def validation_vs_test_row(
    threshold_row: pd.Series,
    metadata: pd.Series,
    test_metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model": str(metadata["model"]),
        "representation": str(metadata["representation"]),
        "source_experiment": str(threshold_row["source_baseline_experiment"]),
        "validation_threshold": float(threshold_row["selected_threshold"]),
        "validation_recall": float(threshold_row["selected_recall"]),
        "test_recall": float(test_metrics["recall"]),
        "recall_delta": float(test_metrics["recall"] - threshold_row["selected_recall"]),
        "validation_precision": float(threshold_row["selected_precision"]),
        "test_precision": float(test_metrics["precision"]),
        "precision_delta": float(
            test_metrics["precision"] - threshold_row["selected_precision"]
        ),
        "validation_fnr": float(threshold_row["selected_fnr"]),
        "test_fnr": float(test_metrics["fnr"]),
        "validation_fn": int(threshold_row["selected_fn"]),
        "test_fn": int(test_metrics["fn"]),
        "validation_fp": int(threshold_row["selected_fp"]),
        "test_fp": int(test_metrics["fp"]),
        "target_recall_maintained_on_test": bool(test_metrics["recall"] >= 0.95),
    }


def assert_ranking_metrics_equal(
    baseline_metrics: dict[str, Any],
    tuned_metrics: dict[str, Any],
    tolerance: float = 1e-12,
) -> None:
    for metric_name in ["average_precision", "pr_auc"]:
        if not np.isclose(
            baseline_metrics[metric_name],
            tuned_metrics[metric_name],
            rtol=0.0,
            atol=tolerance,
        ):
            raise ValueError(f"{metric_name} divergiu entre baseline e tuned.")


def phishing_probability_index(classes) -> int:
    class_array = np.asarray(classes)
    matching_indexes = np.where(class_array == 1)[0]
    if len(matching_indexes) != 1:
        raise ValueError("Classe positiva phishing=1 nao encontrada em model.classes_.")
    return int(matching_indexes[0])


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
        raise ValueError(f"Threshold congelado ausente ou duplicado: {experiment_id}")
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


def _validate_test_inputs(test_df: pd.DataFrame, lexical_df: pd.DataFrame, X_tfidf) -> None:
    if len(test_df) != 5000:
        raise ValueError(f"test.csv deveria ter 5000 linhas, tem {len(test_df)}.")
    if set(test_df["label"].astype(int).unique().tolist()) != {0, 1}:
        raise ValueError("test.csv deve conter as classes 0 e 1.")
    if len(lexical_df) != len(test_df):
        raise ValueError("test_lexical.csv nao tem o mesmo numero de linhas de test.csv.")
    if lexical_df[LEXICAL_FEATURE_NAMES].shape != (len(test_df), 34):
        raise ValueError("test_lexical.csv nao possui shape esperado (5000, 34).")
    for column in ["url", "label", "source", "collected_at"]:
        left = lexical_df[column].fillna("<NA>").astype(str).tolist()
        right = test_df[column].fillna("<NA>").astype(str).tolist()
        if left != right:
            raise ValueError(f"test_lexical.csv desalinhado na coluna {column}.")
    if not sparse.issparse(X_tfidf):
        raise ValueError("test_tfidf.npz deve permanecer esparso.")
    if X_tfidf.shape[0] != len(test_df):
        raise ValueError("test_tfidf.npz nao tem 5000 linhas.")
    if X_tfidf.shape[1] != 100000:
        raise ValueError("test_tfidf.npz nao tem 100000 colunas.")


def _validate_probability_scores(scores) -> None:
    score_array = np.asarray(scores, dtype=float)
    if ((score_array < 0.0) | (score_array > 1.0)).any():
        raise ValueError("Scores probabilisticos fora do intervalo [0, 1].")


def _validate_test_prediction_alignment(prediction_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    if len(prediction_df) != len(test_df):
        raise ValueError("Predictions oficiais nao possuem 5000 linhas.")
    if prediction_df["row_id"].tolist() != list(range(len(test_df))):
        raise ValueError("row_id oficial desalinhado.")
    if prediction_df["url"].tolist() != test_df["url"].tolist():
        raise ValueError("URLs oficiais desalinhadas.")
    if prediction_df["label"].astype(int).tolist() != test_df["label"].astype(int).tolist():
        raise ValueError("Labels oficiais desalinhados.")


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
    evaluate_official_test()
