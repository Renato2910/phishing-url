from __future__ import annotations

import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier

from src.config import (
    RANDOM_FOREST_LEXICAL_FEATURE_IMPORTANCE_PATH,
    RANDOM_FOREST_LEXICAL_MODEL_PATH,
    RANDOM_FOREST_LEXICAL_VALIDATION_PREDICTIONS_PATH,
    RANDOM_STATE,
    TRAIN_DATA_PATH,
    TRAIN_LEXICAL_FEATURES_PATH,
    VALIDATION_DATA_PATH,
    VALIDATION_LEXICAL_FEATURES_PATH,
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


EXPERIMENT_ID = "random_forest_lexical_baseline"
MODEL_NAME = "RandomForestClassifier"
SCORE_TYPE = "probability"
RANDOM_FOREST_CONFIG = {
    "n_estimators": 300,
    "criterion": "gini",
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "bootstrap": True,
    "class_weight": None,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def train_random_forest_baseline() -> dict[str, Any]:
    train_split_df = _read_split(TRAIN_DATA_PATH, "train")
    validation_split_df = _read_split(VALIDATION_DATA_PATH, "validation")
    train_df = pd.read_csv(TRAIN_LEXICAL_FEATURES_PATH)
    validation_df = pd.read_csv(VALIDATION_LEXICAL_FEATURES_PATH)
    _validate_lexical_inputs(train_df, validation_df, train_split_df, validation_split_df)

    X_train = train_df[LEXICAL_FEATURE_NAMES]
    y_train = train_df["label"].astype(int)
    X_validation = validation_df[LEXICAL_FEATURE_NAMES]
    y_validation = validation_df["label"].astype(int)

    if X_train.shape != (len(train_split_df), len(LEXICAL_FEATURE_NAMES)):
        raise ValueError(f"Shape inesperado de X_train: {X_train.shape}")
    if X_validation.shape != (len(validation_split_df), len(LEXICAL_FEATURE_NAMES)):
        raise ValueError(f"Shape inesperado de X_validation: {X_validation.shape}")

    model = RandomForestClassifier(**RANDOM_FOREST_CONFIG)
    return _fit_evaluate_and_save(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        validation_df=validation_split_df,
    )


def _fit_evaluate_and_save(
    model: RandomForestClassifier,
    X_train,
    y_train,
    X_validation,
    y_validation,
    validation_df: pd.DataFrame,
) -> dict[str, Any]:
    RANDOM_FOREST_LEXICAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_seconds = time.perf_counter() - start_time

    phishing_class_index = phishing_probability_index(model.classes_)
    evaluation_result = score_and_evaluate(
        y_true=y_validation,
        score_function=lambda: model.predict_proba(X_validation)[:, phishing_class_index],
        threshold=DEFAULT_THRESHOLD,
    )
    predict_matches_threshold = np.array_equal(
        evaluation_result.predictions,
        np.asarray(model.predict(X_validation), dtype=int),
    )
    prediction_alignment = compare_threshold_predictions_with_model_predict(
        scores=evaluation_result.scores,
        threshold_predictions=evaluation_result.predictions,
        model_predictions=np.asarray(model.predict(X_validation), dtype=int),
        threshold=DEFAULT_THRESHOLD,
    )
    if prediction_alignment["non_tie_divergence_count"] > 0:
        raise ValueError(f"{EXPERIMENT_ID}: predict() difere de score >= 0.5.")

    joblib.dump(model, RANDOM_FOREST_LEXICAL_MODEL_PATH)
    model_fingerprint = artifact_sha256(RANDOM_FOREST_LEXICAL_MODEL_PATH)
    predictions_output_path = save_predictions(
        output_path=RANDOM_FOREST_LEXICAL_VALIDATION_PREDICTIONS_PATH,
        validation_df=validation_df,
        scores=evaluation_result.scores,
        predictions=evaluation_result.predictions,
    )
    feature_importance_df = feature_importance_table(
        feature_names=LEXICAL_FEATURE_NAMES,
        importances=model.feature_importances_,
    )
    feature_importance_path = save_feature_importance(feature_importance_df)
    feature_importance_summary = summarize_feature_importance(feature_importance_df)
    forest_stats = forest_complexity_stats(model)

    created_at = datetime.now(timezone.utc).isoformat()
    result_row = metrics_row(
        experiment_id=EXPERIMENT_ID,
        model=MODEL_NAME,
        representation="lexical",
        train_split="train",
        evaluation_split="validation",
        threshold=DEFAULT_THRESHOLD,
        threshold_operator=">=",
        score_type=SCORE_TYPE,
        random_state=RANDOM_STATE,
        train_rows=int(len(y_train)),
        evaluation_rows=int(len(y_validation)),
        feature_count=len(LEXICAL_FEATURE_NAMES),
        metrics=evaluation_result.metrics,
        confusion=evaluation_result.confusion_matrix,
        train_time_seconds=train_time_seconds,
        inference_time_seconds=evaluation_result.inference_time_seconds,
        model_path=str(RANDOM_FOREST_LEXICAL_MODEL_PATH),
        model_fingerprint=model_fingerprint,
        created_at=created_at,
    )

    payload = {
        "experiment_id": EXPERIMENT_ID,
        "model": MODEL_NAME,
        "representation": "lexical",
        "score_type": SCORE_TYPE,
        "threshold": DEFAULT_THRESHOLD,
        "threshold_operator": ">=",
        "configuration": RANDOM_FOREST_CONFIG,
        "dataset": {
            "train_split": "train",
            "evaluation_split": "validation",
            "train_rows": int(len(y_train)),
            "evaluation_rows": int(len(y_validation)),
            "X_train_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
            "X_validation_shape": [
                int(X_validation.shape[0]),
                int(X_validation.shape[1]),
            ],
            "unused_splits": ["test", "external_legitphish", "temporal_phishtank"],
        },
        "positive_label": 1,
        "phishing_class_index": int(phishing_class_index),
        "model_classes": [int(value) for value in model.classes_],
        "metrics": evaluation_result.metrics,
        "confusion_matrix": evaluation_result.confusion_matrix,
        "timing": {
            "train_time_seconds": train_time_seconds,
            "inference_time_seconds": evaluation_result.inference_time_seconds,
        },
        "artifacts": {
            "model_path": str(RANDOM_FOREST_LEXICAL_MODEL_PATH),
            "model_fingerprint": model_fingerprint,
            "predictions_path": str(predictions_output_path),
            "feature_importance_path": str(feature_importance_path),
        },
        "feature_importance": feature_importance_summary,
        "forest_complexity": forest_stats,
        "precision_recall_curve": evaluation_result.precision_recall_curve,
        "environment": _versions(),
        "validation_checks": {
            "uses_only_lexical_features": True,
            "feature_count_is_34": len(LEXICAL_FEATURE_NAMES) == 34,
            "no_standard_scaler": True,
            "score_type_is_probability": SCORE_TYPE == "probability",
            "threshold_is_default_0_5": DEFAULT_THRESHOLD == 0.5,
            "phishing_class_index_resolved_from_classes": True,
            "prediction_rule_is_score_greater_or_equal_threshold": True,
            "model_predict_matches_threshold_predictions": predict_matches_threshold,
            "prediction_alignment_with_model_predict": prediction_alignment,
            "predictions_aligned": True,
            "test_external_temporal_not_used": True,
            "feature_importance_sum_is_one": bool(
                np.isclose(feature_importance_summary["importance_sum"], 1.0)
            ),
        },
        "validation_passed": bool(
            len(feature_importance_df) == len(LEXICAL_FEATURE_NAMES)
            and prediction_alignment["non_tie_divergence_count"] == 0
            and np.isclose(feature_importance_summary["importance_sum"], 1.0)
        ),
    }

    save_experiment_json(EXPERIMENT_ID, payload)
    backfill_score_type_in_experiment_jsons()
    update_model_results(result_row)
    print(
        f"{EXPERIMENT_ID}: recall={payload['metrics']['recall']:.6f} "
        f"fn={payload['confusion_matrix']['fn']} "
        f"modelo={RANDOM_FOREST_LEXICAL_MODEL_PATH}"
    )
    return payload


def phishing_probability_index(classes) -> int:
    class_array = np.asarray(classes)
    matching_indexes = np.where(class_array == 1)[0]
    if len(matching_indexes) != 1:
        raise ValueError("Classe positiva phishing=1 nao encontrada em model.classes_.")
    return int(matching_indexes[0])


def compare_threshold_predictions_with_model_predict(
    scores,
    threshold_predictions,
    model_predictions,
    threshold: float,
) -> dict[str, int | bool]:
    score_array = np.asarray(scores, dtype=float)
    threshold_prediction_array = np.asarray(threshold_predictions, dtype=int)
    model_prediction_array = np.asarray(model_predictions, dtype=int)
    divergence_mask = threshold_prediction_array != model_prediction_array
    tie_mask = np.isclose(score_array, threshold, rtol=0.0, atol=0.0)
    tie_divergence_mask = divergence_mask & tie_mask
    non_tie_divergence_mask = divergence_mask & ~tie_mask

    return {
        "matches": bool(not divergence_mask.any()),
        "divergence_count": int(divergence_mask.sum()),
        "exact_threshold_tie_count": int(tie_mask.sum()),
        "tie_divergence_count": int(tie_divergence_mask.sum()),
        "non_tie_divergence_count": int(non_tie_divergence_mask.sum()),
        "all_divergences_are_exact_threshold_ties": bool(
            divergence_mask.sum() == tie_divergence_mask.sum()
        ),
    }


def feature_importance_table(feature_names: list[str], importances) -> pd.DataFrame:
    importance_array = np.asarray(importances, dtype=float)
    if len(feature_names) != len(importance_array):
        raise ValueError("Importancias nao batem com a quantidade de features.")
    if np.any(importance_array < 0):
        raise ValueError("Importancias de features nao podem ser negativas.")
    if not np.isclose(float(importance_array.sum()), 1.0):
        raise ValueError("Soma das importancias do Random Forest difere de 1.")

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance_array,
        }
    ).sort_values(
        by=["importance", "feature"],
        ascending=[False, True],
        kind="mergesort",
    )
    importance_df.insert(0, "rank", range(1, len(importance_df) + 1))
    return importance_df[["rank", "feature", "importance"]].reset_index(drop=True)


def save_feature_importance(feature_importance_df: pd.DataFrame) -> Path:
    RANDOM_FOREST_LEXICAL_FEATURE_IMPORTANCE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    feature_importance_df.to_csv(
        RANDOM_FOREST_LEXICAL_FEATURE_IMPORTANCE_PATH,
        index=False,
    )
    return RANDOM_FOREST_LEXICAL_FEATURE_IMPORTANCE_PATH


def summarize_feature_importance(
    feature_importance_df: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "method": "Random Forest impurity-based feature importance",
        "feature_count": int(len(feature_importance_df)),
        "importance_sum": float(feature_importance_df["importance"].sum()),
        "top_features": feature_importance_df.head(10).to_dict(orient="records"),
    }


def forest_complexity_stats(model: RandomForestClassifier) -> dict[str, float | int]:
    depths = np.asarray([tree.tree_.max_depth for tree in model.estimators_], dtype=float)
    node_counts = np.asarray(
        [tree.tree_.node_count for tree in model.estimators_],
        dtype=float,
    )
    leaves = np.asarray([tree.tree_.n_leaves for tree in model.estimators_], dtype=float)

    return {
        "n_estimators": int(len(model.estimators_)),
        "total_nodes": int(node_counts.sum()),
        "mean_tree_depth": float(depths.mean()),
        "max_tree_depth": int(depths.max()),
        "min_tree_depth": int(depths.min()),
        "mean_leaves": float(leaves.mean()),
    }


def comparison_table_from_results(results_path: Path) -> pd.DataFrame:
    results_df = pd.read_csv(results_path)
    expected_experiments = [
        "logreg_lexical_baseline",
        "logreg_tfidf_baseline",
        "linear_svm_lexical_baseline",
        "linear_svm_tfidf_baseline",
        "random_forest_lexical_baseline",
    ]
    label_by_experiment = {
        "logreg_lexical_baseline": "Logistic Regression",
        "logreg_tfidf_baseline": "Logistic Regression",
        "linear_svm_lexical_baseline": "Linear SVM",
        "linear_svm_tfidf_baseline": "Linear SVM",
        "random_forest_lexical_baseline": "Random Forest",
    }
    subset = results_df[results_df["experiment_id"].isin(expected_experiments)].copy()
    subset["experiment_order"] = subset["experiment_id"].map(
        {experiment: index for index, experiment in enumerate(expected_experiments)}
    )
    subset = subset.sort_values("experiment_order")
    subset["Modelo"] = subset["experiment_id"].map(label_by_experiment)
    subset["Representacao"] = subset["representation"].map(
        {"lexical": "Lexical", "tfidf": "TF-IDF"}
    )
    return subset[
        [
            "Modelo",
            "Representacao",
            "recall",
            "fnr",
            "precision",
            "f1",
            "pr_auc",
            "fn",
        ]
    ].reset_index(drop=True)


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

    forbidden_feature_columns = {"url", "label", "source", "collected_at"}
    if forbidden_feature_columns & set(LEXICAL_FEATURE_NAMES):
        raise ValueError("Metadados nao podem aparecer em LEXICAL_FEATURE_NAMES.")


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


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit_learn": sklearn_version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }


if __name__ == "__main__":
    train_random_forest_baseline()
