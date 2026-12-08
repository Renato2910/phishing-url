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
import xgboost
from xgboost import XGBClassifier

from src.config import (
    MODEL_RESULTS_PATH,
    RANDOM_STATE,
    TRAIN_DATA_PATH,
    TRAIN_LEXICAL_FEATURES_PATH,
    VALIDATION_DATA_PATH,
    VALIDATION_LEXICAL_FEATURES_PATH,
    XGBOOST_LEXICAL_BOOSTER_GAIN_IMPORTANCE_PATH,
    XGBOOST_LEXICAL_FEATURE_IMPORTANCE_PATH,
    XGBOOST_LEXICAL_MODEL_PATH,
    XGBOOST_LEXICAL_VALIDATION_PREDICTIONS_PATH,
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


EXPERIMENT_ID = "xgboost_lexical_baseline"
MODEL_NAME = "XGBClassifier"
SCORE_TYPE = "probability"
THRESHOLD_OPERATOR = ">="
XGBOOST_IMPORTANCE_TYPE = "gain"
XGBOOST_CONFIG = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": 0,
}


def train_xgboost_baseline() -> dict[str, Any]:
    train_split_df = _read_split(TRAIN_DATA_PATH, "train")
    validation_split_df = _read_split(VALIDATION_DATA_PATH, "validation")
    train_df = pd.read_csv(TRAIN_LEXICAL_FEATURES_PATH)
    validation_df = pd.read_csv(VALIDATION_LEXICAL_FEATURES_PATH)
    _validate_lexical_inputs(train_df, validation_df, train_split_df, validation_split_df)

    X_train = train_df[LEXICAL_FEATURE_NAMES]
    y_train = train_df["label"].astype(int)
    X_validation = validation_df[LEXICAL_FEATURE_NAMES]
    y_validation = validation_df["label"].astype(int)

    _validate_binary_labels(y_train, "train")
    _validate_binary_labels(y_validation, "validation")
    if X_train.shape != (len(train_split_df), len(LEXICAL_FEATURE_NAMES)):
        raise ValueError(f"Shape inesperado de X_train: {X_train.shape}")
    if X_validation.shape != (len(validation_split_df), len(LEXICAL_FEATURE_NAMES)):
        raise ValueError(f"Shape inesperado de X_validation: {X_validation.shape}")

    model = XGBClassifier(
        **XGBOOST_CONFIG,
        importance_type=XGBOOST_IMPORTANCE_TYPE,
    )
    return _fit_evaluate_and_save(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        validation_df=validation_split_df,
    )


def _fit_evaluate_and_save(
    model: XGBClassifier,
    X_train: pd.DataFrame,
    y_train,
    X_validation: pd.DataFrame,
    y_validation,
    validation_df: pd.DataFrame,
) -> dict[str, Any]:
    XGBOOST_LEXICAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_seconds = time.perf_counter() - start_time

    phishing_class_index = phishing_probability_index(model.classes_)
    evaluation_result = score_and_evaluate(
        y_true=y_validation,
        score_function=lambda: model.predict_proba(X_validation)[:, phishing_class_index],
        threshold=DEFAULT_THRESHOLD,
    )
    validate_probability_scores(evaluation_result.scores)
    model_predictions = np.asarray(model.predict(X_validation), dtype=int)
    prediction_alignment = compare_threshold_predictions_with_model_predict(
        scores=evaluation_result.scores,
        threshold_predictions=evaluation_result.predictions,
        model_predictions=model_predictions,
        threshold=DEFAULT_THRESHOLD,
    )
    if prediction_alignment["non_tie_divergence_count"] > 0:
        raise ValueError(f"{EXPERIMENT_ID}: predict() difere de score >= 0.5.")

    joblib.dump(model, XGBOOST_LEXICAL_MODEL_PATH)
    model_fingerprint = artifact_sha256(XGBOOST_LEXICAL_MODEL_PATH)
    predictions_output_path = save_predictions(
        output_path=XGBOOST_LEXICAL_VALIDATION_PREDICTIONS_PATH,
        validation_df=validation_df,
        scores=evaluation_result.scores,
        predictions=evaluation_result.predictions,
    )

    booster = model.get_booster()
    feature_importance_df = feature_importance_table(
        feature_names=LEXICAL_FEATURE_NAMES,
        importances=model.feature_importances_,
        importance_type=f"feature_importances_{XGBOOST_IMPORTANCE_TYPE}",
    )
    booster_gain_df = booster_gain_table(
        feature_names=LEXICAL_FEATURE_NAMES,
        booster=booster,
    )
    feature_importance_path = save_feature_importance(
        feature_importance_df,
        XGBOOST_LEXICAL_FEATURE_IMPORTANCE_PATH,
    )
    booster_gain_path = save_feature_importance(
        booster_gain_df,
        XGBOOST_LEXICAL_BOOSTER_GAIN_IMPORTANCE_PATH,
    )
    feature_importance_summary = summarize_feature_importance(
        feature_importance_df=feature_importance_df,
        booster_gain_df=booster_gain_df,
    )
    tree_stats = tree_complexity_stats(model=model, X_train=X_train)

    created_at = datetime.now(timezone.utc).isoformat()
    result_row = metrics_row(
        experiment_id=EXPERIMENT_ID,
        model=MODEL_NAME,
        representation="lexical",
        train_split="train",
        evaluation_split="validation",
        threshold=DEFAULT_THRESHOLD,
        threshold_operator=THRESHOLD_OPERATOR,
        score_type=SCORE_TYPE,
        random_state=RANDOM_STATE,
        train_rows=int(len(y_train)),
        evaluation_rows=int(len(y_validation)),
        feature_count=len(LEXICAL_FEATURE_NAMES),
        metrics=evaluation_result.metrics,
        confusion=evaluation_result.confusion_matrix,
        train_time_seconds=train_time_seconds,
        inference_time_seconds=evaluation_result.inference_time_seconds,
        model_path=str(XGBOOST_LEXICAL_MODEL_PATH),
        model_fingerprint=model_fingerprint,
        created_at=created_at,
    )

    payload = {
        "experiment_id": EXPERIMENT_ID,
        "model": MODEL_NAME,
        "representation": "lexical",
        "score_type": SCORE_TYPE,
        "threshold": DEFAULT_THRESHOLD,
        "threshold_operator": THRESHOLD_OPERATOR,
        "configuration": {
            "classifier": XGBOOST_CONFIG,
            "importance_type_for_feature_importances": XGBOOST_IMPORTANCE_TYPE,
            "standard_scaler": False,
            "early_stopping": False,
            "scale_pos_weight": None,
        },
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
            "feature_names": LEXICAL_FEATURE_NAMES,
        },
        "positive_label": 1,
        "negative_label": 0,
        "phishing_class_index": int(phishing_class_index),
        "model_classes": [int(value) for value in model.classes_],
        "metrics": evaluation_result.metrics,
        "confusion_matrix": evaluation_result.confusion_matrix,
        "timing": {
            "train_time_seconds": train_time_seconds,
            "inference_time_seconds": evaluation_result.inference_time_seconds,
        },
        "artifacts": {
            "model_path": str(XGBOOST_LEXICAL_MODEL_PATH),
            "model_fingerprint": model_fingerprint,
            "predictions_path": str(predictions_output_path),
            "feature_importance_path": str(feature_importance_path),
            "booster_gain_importance_path": str(booster_gain_path),
        },
        "feature_importance": feature_importance_summary,
        "tree_complexity": tree_stats,
        "precision_recall_curve": evaluation_result.precision_recall_curve,
        "environment": _versions(),
        "validation_checks": {
            "uses_only_lexical_features": True,
            "feature_count_is_34": len(LEXICAL_FEATURE_NAMES) == 34,
            "feature_order_matches_lexical_feature_names": (
                X_train.columns.tolist() == LEXICAL_FEATURE_NAMES
            ),
            "no_standard_scaler": True,
            "no_early_stopping": True,
            "score_type_is_probability": SCORE_TYPE == "probability",
            "scores_are_finite": bool(np.isfinite(evaluation_result.scores).all()),
            "scores_are_probabilities": bool(
                ((evaluation_result.scores >= 0.0) & (evaluation_result.scores <= 1.0)).all()
            ),
            "threshold_is_default_0_5": DEFAULT_THRESHOLD == 0.5,
            "threshold_operator_is_greater_equal": THRESHOLD_OPERATOR == ">=",
            "phishing_class_index_resolved_from_classes": True,
            "prediction_rule_is_score_greater_or_equal_threshold": True,
            "prediction_alignment_with_model_predict": prediction_alignment,
            "predictions_aligned": True,
            "test_external_temporal_not_used": True,
            "feature_importance_has_34_features": len(feature_importance_df) == 34,
            "booster_gain_has_34_features": len(booster_gain_df) == 34,
        },
        "validation_passed": bool(
            prediction_alignment["non_tie_divergence_count"] == 0
            and len(feature_importance_df) == len(LEXICAL_FEATURE_NAMES)
            and len(booster_gain_df) == len(LEXICAL_FEATURE_NAMES)
            and np.isfinite(evaluation_result.scores).all()
            and ((evaluation_result.scores >= 0.0) & (evaluation_result.scores <= 1.0)).all()
        ),
    }

    save_experiment_json(EXPERIMENT_ID, payload)
    backfill_score_type_in_experiment_jsons()
    update_model_results(result_row)
    print(
        f"{EXPERIMENT_ID}: recall={payload['metrics']['recall']:.6f} "
        f"fn={payload['confusion_matrix']['fn']} "
        f"modelo={XGBOOST_LEXICAL_MODEL_PATH}"
    )
    return payload


def phishing_probability_index(classes) -> int:
    class_array = np.asarray(classes)
    matching_indexes = np.where(class_array == 1)[0]
    if len(matching_indexes) != 1:
        raise ValueError("Classe positiva phishing=1 nao encontrada em model.classes_.")
    return int(matching_indexes[0])


def validate_probability_scores(scores) -> None:
    score_array = np.asarray(scores, dtype=float)
    if not np.isfinite(score_array).all():
        raise ValueError("Scores do XGBoost possuem valores nao finitos.")
    if ((score_array < 0.0) | (score_array > 1.0)).any():
        raise ValueError("Scores do XGBoost devem estar no intervalo [0, 1].")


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


def feature_importance_table(
    feature_names: list[str],
    importances,
    importance_type: str,
) -> pd.DataFrame:
    importance_array = np.asarray(importances, dtype=float)
    if len(feature_names) != len(importance_array):
        raise ValueError("Importancias nao batem com a quantidade de features.")
    if np.any(importance_array < 0):
        raise ValueError("Importancias de features nao podem ser negativas.")

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance_array,
            "importance_type": importance_type,
        }
    ).sort_values(
        by=["importance", "feature"],
        ascending=[False, True],
        kind="mergesort",
    )
    importance_df.insert(0, "rank", range(1, len(importance_df) + 1))
    return importance_df[
        ["rank", "feature", "importance", "importance_type"]
    ].reset_index(drop=True)


def booster_gain_table(feature_names: list[str], booster) -> pd.DataFrame:
    raw_scores = booster.get_score(importance_type=XGBOOST_IMPORTANCE_TYPE)
    mapped_scores = []
    for index, feature_name in enumerate(feature_names):
        mapped_scores.append(
            float(raw_scores.get(feature_name, raw_scores.get(f"f{index}", 0.0)))
        )
    return feature_importance_table(
        feature_names=feature_names,
        importances=np.asarray(mapped_scores, dtype=float),
        importance_type=f"booster_{XGBOOST_IMPORTANCE_TYPE}",
    )


def save_feature_importance(feature_importance_df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_importance_df.to_csv(output_path, index=False)
    return output_path


def summarize_feature_importance(
    feature_importance_df: pd.DataFrame,
    booster_gain_df: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "method": "XGBoost gain-based feature importance",
        "feature_importances": {
            "importance_type": f"feature_importances_{XGBOOST_IMPORTANCE_TYPE}",
            "feature_count": int(len(feature_importance_df)),
            "top_features": feature_importance_df.head(10).to_dict(orient="records"),
        },
        "booster_get_score": {
            "importance_type": f"booster_{XGBOOST_IMPORTANCE_TYPE}",
            "feature_count": int(len(booster_gain_df)),
            "features_with_zero_gain": int((booster_gain_df["importance"] == 0).sum()),
            "top_features": booster_gain_df.head(10).to_dict(orient="records"),
        },
    }


def tree_complexity_stats(model: XGBClassifier, X_train: pd.DataFrame) -> dict[str, Any]:
    booster = model.get_booster()
    try:
        boosted_rounds = int(booster.num_boosted_rounds())
    except AttributeError:
        boosted_rounds = len(booster.get_dump())

    return {
        "n_estimators_configured": int(XGBOOST_CONFIG["n_estimators"]),
        "n_features": int(X_train.shape[1]),
        "n_classes": int(len(model.classes_)),
        "effective_tree_count": int(len(booster.get_dump())),
        "boosted_rounds": boosted_rounds,
    }


def comparison_table_from_results(results_path: Path = MODEL_RESULTS_PATH) -> pd.DataFrame:
    results_df = pd.read_csv(results_path)
    expected_experiments = [
        "logreg_lexical_baseline",
        "logreg_tfidf_baseline",
        "linear_svm_lexical_baseline",
        "linear_svm_tfidf_baseline",
        "random_forest_lexical_baseline",
        "xgboost_lexical_baseline",
    ]
    label_by_experiment = {
        "logreg_lexical_baseline": "Logistic Regression",
        "logreg_tfidf_baseline": "Logistic Regression",
        "linear_svm_lexical_baseline": "Linear SVM",
        "linear_svm_tfidf_baseline": "Linear SVM",
        "random_forest_lexical_baseline": "Random Forest",
        "xgboost_lexical_baseline": "XGBoost",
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


def lexical_comparison_table_from_results(
    results_path: Path = MODEL_RESULTS_PATH,
) -> pd.DataFrame:
    comparison_df = comparison_table_from_results(results_path)
    lexical_df = comparison_df[comparison_df["Representacao"] == "Lexical"].copy()
    return lexical_df[["Modelo", "recall", "fnr", "fn", "pr_auc"]].reset_index(
        drop=True
    )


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


def _validate_binary_labels(labels, split_name: str) -> None:
    unique_labels = set(pd.Series(labels).astype(int).unique().tolist())
    if unique_labels != {0, 1}:
        raise ValueError(f"{split_name}: labels devem ser exatamente {{0, 1}}.")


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
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }


if __name__ == "__main__":
    train_xgboost_baseline()
