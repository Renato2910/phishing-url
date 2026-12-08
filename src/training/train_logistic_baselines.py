from __future__ import annotations

import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from sklearn import __version__ as sklearn_version
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    LOGREG_LEXICAL_MODEL_PATH,
    LOGREG_LEXICAL_VALIDATION_PREDICTIONS_PATH,
    LOGREG_TFIDF_MODEL_PATH,
    LOGREG_TFIDF_VALIDATION_PREDICTIONS_PATH,
    RANDOM_STATE,
    TRAIN_DATA_PATH,
    TRAIN_LEXICAL_FEATURES_PATH,
    TRAIN_TFIDF_FEATURES_PATH,
    VALIDATION_DATA_PATH,
    VALIDATION_LEXICAL_FEATURES_PATH,
    VALIDATION_TFIDF_FEATURES_PATH,
)
from src.evaluation import DEFAULT_THRESHOLD, metrics_row, score_and_evaluate
from src.features.lexical_features import LEXICAL_FEATURE_NAMES
from src.training.results_registry import (
    artifact_sha256,
    backfill_score_type_in_experiment_jsons,
    save_experiment_json,
    save_predictions,
    update_model_results,
)


MODEL_NAME = "LogisticRegression"
LOGREG_CONFIG = {
    "C": 1.0,
    "solver": "liblinear",
    "penalty": "l2",
    "class_weight": None,
    "max_iter": 2000,
    "random_state": RANDOM_STATE,
}


def train_logistic_baselines() -> None:
    train_split_df = _read_split(TRAIN_DATA_PATH, "train")
    validation_split_df = _read_split(VALIDATION_DATA_PATH, "validation")

    _train_lexical_baseline(train_split_df, validation_split_df)
    _train_tfidf_baseline(train_split_df, validation_split_df)


def _train_lexical_baseline(
    train_split_df: pd.DataFrame,
    validation_split_df: pd.DataFrame,
) -> None:
    experiment_id = "logreg_lexical_baseline"
    representation = "lexical"
    train_df = pd.read_csv(TRAIN_LEXICAL_FEATURES_PATH)
    validation_df = pd.read_csv(VALIDATION_LEXICAL_FEATURES_PATH)
    _validate_lexical_inputs(train_df, validation_df, train_split_df, validation_split_df)

    X_train = train_df[LEXICAL_FEATURE_NAMES]
    y_train = train_df["label"].astype(int)
    X_validation = validation_df[LEXICAL_FEATURE_NAMES]
    y_validation = validation_df["label"].astype(int)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(**LOGREG_CONFIG)),
        ]
    )

    result = _fit_evaluate_and_save(
        experiment_id=experiment_id,
        representation=representation,
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        validation_df=validation_split_df,
        model_path=LOGREG_LEXICAL_MODEL_PATH,
        predictions_path=LOGREG_LEXICAL_VALIDATION_PREDICTIONS_PATH,
        feature_count=len(LEXICAL_FEATURE_NAMES),
        configuration={
            "pipeline": ["StandardScaler", "LogisticRegression"],
            "classifier": LOGREG_CONFIG,
        },
    )
    print(
        f"{experiment_id}: recall={result['metrics']['recall']:.6f} "
        f"fn={result['confusion_matrix']['fn']} "
        f"modelo={LOGREG_LEXICAL_MODEL_PATH}"
    )


def _train_tfidf_baseline(
    train_split_df: pd.DataFrame,
    validation_split_df: pd.DataFrame,
) -> None:
    experiment_id = "logreg_tfidf_baseline"
    representation = "tfidf"
    X_train = sparse.load_npz(TRAIN_TFIDF_FEATURES_PATH).tocsr()
    X_validation = sparse.load_npz(VALIDATION_TFIDF_FEATURES_PATH).tocsr()
    _validate_tfidf_inputs(X_train, X_validation, train_split_df, validation_split_df)

    y_train = train_split_df["label"].astype(int)
    y_validation = validation_split_df["label"].astype(int)
    model = LogisticRegression(**LOGREG_CONFIG)

    result = _fit_evaluate_and_save(
        experiment_id=experiment_id,
        representation=representation,
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        validation_df=validation_split_df,
        model_path=LOGREG_TFIDF_MODEL_PATH,
        predictions_path=LOGREG_TFIDF_VALIDATION_PREDICTIONS_PATH,
        feature_count=int(X_train.shape[1]),
        configuration={
            "classifier": LOGREG_CONFIG,
            "uses_standard_scaler": False,
            "input_matrix": "scipy_sparse_csr",
        },
    )
    print(
        f"{experiment_id}: recall={result['metrics']['recall']:.6f} "
        f"fn={result['confusion_matrix']['fn']} "
        f"modelo={LOGREG_TFIDF_MODEL_PATH}"
    )


def _fit_evaluate_and_save(
    experiment_id: str,
    representation: str,
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
    validation_df: pd.DataFrame,
    model_path: Path,
    predictions_path: Path,
    feature_count: int,
    configuration: dict[str, Any],
) -> dict[str, Any]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    convergence_warnings: list[str] = []

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        start_time = time.perf_counter()
        model.fit(X_train, y_train)
        train_time_seconds = time.perf_counter() - start_time

    for warning in caught_warnings:
        if issubclass(warning.category, ConvergenceWarning):
            convergence_warnings.append(str(warning.message))

    evaluation_result = score_and_evaluate(
        y_true=y_validation,
        score_function=lambda: model.predict_proba(X_validation)[:, 1],
        threshold=DEFAULT_THRESHOLD,
    )

    joblib.dump(model, model_path)
    model_fingerprint = artifact_sha256(model_path)
    predictions_output_path = save_predictions(
        output_path=predictions_path,
        validation_df=validation_df,
        scores=evaluation_result.scores,
        predictions=evaluation_result.predictions,
    )

    created_at = datetime.now(timezone.utc).isoformat()
    n_iter = _extract_n_iter(model)
    result_row = metrics_row(
        experiment_id=experiment_id,
        model=MODEL_NAME,
        representation=representation,
        train_split="train",
        evaluation_split="validation",
        threshold=DEFAULT_THRESHOLD,
        threshold_operator=">=",
        score_type="probability",
        random_state=RANDOM_STATE,
        train_rows=int(len(y_train)),
        evaluation_rows=int(len(y_validation)),
        feature_count=feature_count,
        metrics=evaluation_result.metrics,
        confusion=evaluation_result.confusion_matrix,
        train_time_seconds=train_time_seconds,
        inference_time_seconds=evaluation_result.inference_time_seconds,
        model_path=str(model_path),
        model_fingerprint=model_fingerprint,
        created_at=created_at,
    )

    payload = {
        "experiment_id": experiment_id,
        "model": MODEL_NAME,
        "representation": representation,
        "configuration": configuration,
        "dataset": {
            "train_split": "train",
            "evaluation_split": "validation",
            "train_rows": int(len(y_train)),
            "evaluation_rows": int(len(y_validation)),
        },
        "threshold": DEFAULT_THRESHOLD,
        "threshold_operator": ">=",
        "score_type": "probability",
        "positive_label": 1,
        "metrics": evaluation_result.metrics,
        "confusion_matrix": evaluation_result.confusion_matrix,
        "timing": {
            "train_time_seconds": train_time_seconds,
            "inference_time_seconds": evaluation_result.inference_time_seconds,
        },
        "artifacts": {
            "model_path": str(model_path),
            "model_fingerprint": model_fingerprint,
            "predictions_path": str(predictions_output_path),
        },
        "training": {
            "n_iter": n_iter,
            "convergence_warnings": convergence_warnings,
            "convergence_warning_count": len(convergence_warnings),
        },
        "precision_recall_curve": evaluation_result.precision_recall_curve,
        "versions": _versions(),
        "validation_checks": {
            "threshold_is_default_0_5": DEFAULT_THRESHOLD == 0.5,
            "uses_only_validation_split": True,
            "test_split_not_used": True,
            "predictions_aligned": True,
        },
        "validation_passed": len(convergence_warnings) == 0,
    }

    save_experiment_json(experiment_id, payload)
    backfill_score_type_in_experiment_jsons()
    update_model_results(result_row)
    return payload


def _read_split(path: Path, split_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Split ausente: {path}")
    df = pd.read_csv(path)
    required_columns = {"url", "label", "source", "collected_at"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"{split_name} sem colunas obrigatorias: {missing_columns}")
    return df


def _validate_lexical_inputs(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    train_split_df: pd.DataFrame,
    validation_split_df: pd.DataFrame,
) -> None:
    _validate_metadata_alignment(train_df, train_split_df, "train lexical")
    _validate_metadata_alignment(validation_df, validation_split_df, "validation lexical")

    if train_df[LEXICAL_FEATURE_NAMES].shape[1] != 34:
        raise ValueError("Features lexicais de treino nao possuem 34 colunas.")
    if validation_df[LEXICAL_FEATURE_NAMES].shape[1] != 34:
        raise ValueError("Features lexicais de validacao nao possuem 34 colunas.")
    if train_df[LEXICAL_FEATURE_NAMES].columns.tolist() != LEXICAL_FEATURE_NAMES:
        raise ValueError("Colunas lexicais de treino fora da ordem oficial.")
    if validation_df[LEXICAL_FEATURE_NAMES].columns.tolist() != LEXICAL_FEATURE_NAMES:
        raise ValueError("Colunas lexicais de validacao fora da ordem oficial.")


def _validate_tfidf_inputs(
    X_train,
    X_validation,
    train_split_df: pd.DataFrame,
    validation_split_df: pd.DataFrame,
) -> None:
    if X_train.shape[0] != len(train_split_df):
        raise ValueError("Linhas TF-IDF de treino nao batem com train.csv.")
    if X_validation.shape[0] != len(validation_split_df):
        raise ValueError("Linhas TF-IDF de validacao nao batem com validation.csv.")
    if X_train.shape[1] != X_validation.shape[1]:
        raise ValueError("Treino e validacao TF-IDF possuem numero de colunas diferente.")
    if X_train.shape[1] != 100000:
        raise ValueError("TF-IDF nao possui 100000 colunas esperadas nesta etapa.")
    if not sparse.issparse(X_train) or not sparse.issparse(X_validation):
        raise ValueError("TF-IDF deve permanecer esparso.")


def _validate_metadata_alignment(
    feature_df: pd.DataFrame,
    split_df: pd.DataFrame,
    dataset_name: str,
) -> None:
    if len(feature_df) != len(split_df):
        raise ValueError(f"{dataset_name}: linhas nao batem com split.")
    for column in ["url", "label", "source", "collected_at"]:
        left = feature_df[column].fillna("<NA>").astype(str).tolist()
        right = split_df[column].fillna("<NA>").astype(str).tolist()
        if left != right:
            raise ValueError(f"{dataset_name}: coluna {column} nao esta alinhada.")


def _extract_n_iter(model) -> list[int]:
    classifier = model
    if isinstance(model, Pipeline):
        classifier = model.named_steps["classifier"]
    return np.asarray(classifier.n_iter_, dtype=int).tolist()


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn_version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }


if __name__ == "__main__":
    train_logistic_baselines()
