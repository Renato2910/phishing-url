from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.config import (
    EXTERNAL_VALIDATION_RESULTS_PATH,
    FROZEN_THRESHOLDS_PATH,
    MODEL_RESULTS_PATH,
    OFFICIAL_TEST_RESULTS_PATH,
    PHISHTANK_TEMPORAL_RECENT_365D_PATH,
    PHISHTANK_TEMPORAL_RECENT_LEXICAL_FEATURES_PATH,
    PHISHTANK_TEMPORAL_RECENT_TFIDF_FEATURES_PATH,
    TEMPORAL_AGE_BUCKET_RESULTS_PATH,
    TEMPORAL_EXPERIMENTS_DIR,
    TEMPORAL_EXTERNAL_COMPARISON_PATH,
    TEMPORAL_FEATURES_MANIFEST_PATH,
    TEMPORAL_GENERALIZATION_RECALL_SUMMARY_PATH,
    TEMPORAL_INTERNAL_TEST_COMPARISON_PATH,
    TEMPORAL_METRICS_DIR,
    TEMPORAL_MONTHLY_RESULTS_PATH,
    TEMPORAL_PREDICTIONS_DIR,
    TEMPORAL_RECENT_365D_MANIFEST_PATH,
    TEMPORAL_RESULTS_PATH,
    THRESHOLD_SELECTION_PATH,
)
from src.evaluation.evaluate_external_legitphish import _validate_model_fingerprint
from src.evaluation.evaluate_official_test import (
    BASELINE_OPERATING_POINT,
    EXPERIMENT_CONFIGS,
    THRESHOLD_OPERATOR,
    TUNED_OPERATING_POINT,
    score_frozen_model,
)
from src.features.generate_temporal_features import (
    load_and_validate_temporal_dataset,
    validate_lexical_features,
    validate_tfidf_matrix,
)
from src.features.lexical_features import LEXICAL_FEATURE_NAMES
from src.datasets.prepare_temporal_recent_dataset import (
    TEMPORAL_REFERENCE_FIELD,
    TEMPORAL_WINDOW_DAYS,
)
from src.datasets.prepare_temporal_snapshot import parse_timestamp_series
from src.training.results_registry import artifact_sha256


EVALUATION_DATASET = "PhishTank"
TRAINING_DATASET = "PhreshPhish"
METRICS_NOT_APPLICABLE_REASON = "single_positive_class_dataset"
AGE_BUCKETS = [
    ("0-30", 0.0, 30.0),
    ("31-90", 30.0, 90.0),
    ("91-180", 90.0, 180.0),
    ("181-365", 180.0, 365.0),
]
TEMPORAL_PREDICTION_NAMES = {
    "logreg_lexical_baseline": "logreg_lexical_temporal_365d.csv",
    "logreg_tfidf_baseline": "logreg_tfidf_temporal_365d.csv",
    "linear_svm_lexical_baseline": "linear_svm_lexical_temporal_365d.csv",
    "linear_svm_tfidf_baseline": "linear_svm_tfidf_temporal_365d.csv",
    "random_forest_lexical_baseline": "random_forest_lexical_temporal_365d.csv",
    "xgboost_lexical_baseline": "xgboost_lexical_temporal_365d.csv",
}


def evaluate_temporal_generalization() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    temporal_df, recent_manifest = load_and_validate_temporal_dataset()
    features_manifest = load_and_validate_temporal_features_manifest(temporal_df)
    temporal_dataset_fingerprint = artifact_sha256(PHISHTANK_TEMPORAL_RECENT_365D_PATH)

    lexical_df = pd.read_csv(PHISHTANK_TEMPORAL_RECENT_LEXICAL_FEATURES_PATH)
    validate_temporal_lexical_frame(lexical_df, temporal_df)
    X_temporal_tfidf = sparse.load_npz(PHISHTANK_TEMPORAL_RECENT_TFIDF_FEATURES_PATH).tocsr()
    validate_tfidf_matrix(
        X_temporal_tfidf,
        row_count=len(temporal_df),
        vocabulary_size=int(features_manifest["vocabulary_size"]),
    )

    model_results_df = pd.read_csv(MODEL_RESULTS_PATH)
    official_test_df = pd.read_csv(OFFICIAL_TEST_RESULTS_PATH)
    threshold_selection_df = pd.read_csv(THRESHOLD_SELECTION_PATH)
    external_results_df = pd.read_csv(EXTERNAL_VALIDATION_RESULTS_PATH)
    frozen_thresholds = load_frozen_thresholds()
    frozen_thresholds_fingerprint = artifact_sha256(FROZEN_THRESHOLDS_PATH)
    validate_frozen_threshold_fingerprint(official_test_df, frozen_thresholds_fingerprint)

    TEMPORAL_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    TEMPORAL_EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    TEMPORAL_PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    temporal_rows: list[dict[str, Any]] = []
    monthly_rows: list[dict[str, Any]] = []
    bucket_rows: list[dict[str, Any]] = []
    internal_rows: list[dict[str, Any]] = []
    external_rows: list[dict[str, Any]] = []
    generalization_rows: list[dict[str, Any]] = []

    for experiment_id, config in EXPERIMENT_CONFIGS.items():
        metadata = baseline_metadata(model_results_df, experiment_id)
        frozen = frozen_thresholds[experiment_id]
        validate_frozen_metadata(experiment_id, frozen, metadata)
        model_fingerprint = _validate_model_fingerprint(
            experiment_id=experiment_id,
            model_path=Path(config["model_path"]),
            metadata=metadata,
        )
        model = joblib.load(config["model_path"])
        X_temporal = (
            lexical_df[LEXICAL_FEATURE_NAMES]
            if config["representation"] == "lexical"
            else X_temporal_tfidf
        )
        scores, inference_time_seconds = score_frozen_model(
            model=model,
            X_test=X_temporal,
            score_method=config["score_method"],
        )
        if str(metadata["score_type"]) == "probability":
            validate_probability_scores(scores)

        baseline_threshold = float(frozen["baseline_threshold"])
        selected_threshold = float(frozen["selected_threshold"])
        prediction_df = build_temporal_predictions(
            temporal_df=temporal_df,
            scores=scores,
            baseline_threshold=baseline_threshold,
            selected_threshold=selected_threshold,
        )
        prediction_path = TEMPORAL_PREDICTIONS_DIR / TEMPORAL_PREDICTION_NAMES[experiment_id]
        prediction_df.to_csv(prediction_path, index=False)

        model_temporal_metrics: dict[str, dict[str, Any]] = {}
        for operating_point, threshold, threshold_source, prediction_col in [
            (
                BASELINE_OPERATING_POINT,
                baseline_threshold,
                "fixed_baseline",
                "baseline_prediction",
            ),
            (
                TUNED_OPERATING_POINT,
                selected_threshold,
                "phreshphish_validation",
                "tuned_prediction",
            ),
        ]:
            metrics = temporal_metrics(prediction_df[prediction_col])
            model_temporal_metrics[operating_point] = metrics
            temporal_rows.append(
                temporal_result_row(
                    experiment_id=experiment_id,
                    metadata=metadata,
                    operating_point=operating_point,
                    threshold=threshold,
                    threshold_source=threshold_source,
                    metrics=metrics,
                    inference_time_seconds=inference_time_seconds,
                    model_fingerprint=model_fingerprint,
                    frozen_thresholds_fingerprint=frozen_thresholds_fingerprint,
                    temporal_dataset_fingerprint=temporal_dataset_fingerprint,
                    evaluation_rows=len(temporal_df),
                )
            )
            monthly_rows.extend(
                temporal_monthly_rows(
                    metadata=metadata,
                    operating_point=operating_point,
                    threshold=threshold,
                    prediction_df=prediction_df,
                    prediction_col=prediction_col,
                    recent_manifest=recent_manifest,
                )
            )
            bucket_rows.extend(
                temporal_age_bucket_rows(
                    metadata=metadata,
                    operating_point=operating_point,
                    prediction_df=prediction_df,
                    prediction_col=prediction_col,
                )
            )

        internal_rows.append(
            internal_test_vs_temporal_row(
                official_test_df=official_test_df,
                metadata=metadata,
                experiment_id=experiment_id,
                threshold=selected_threshold,
                temporal_metrics=model_temporal_metrics[TUNED_OPERATING_POINT],
            )
        )
        external_rows.append(
            external_vs_temporal_row(
                external_results_df=external_results_df,
                metadata=metadata,
                experiment_id=experiment_id,
                temporal_metrics=model_temporal_metrics[TUNED_OPERATING_POINT],
            )
        )
        generalization_rows.append(
            generalization_recall_row(
                threshold_selection_df=threshold_selection_df,
                official_test_df=official_test_df,
                external_results_df=external_results_df,
                metadata=metadata,
                experiment_id=experiment_id,
                temporal_metrics=model_temporal_metrics[TUNED_OPERATING_POINT],
            )
        )
        save_temporal_experiment_json(
            output_path=TEMPORAL_EXPERIMENTS_DIR
            / f"{experiment_id.removesuffix('_baseline')}_temporal.json",
            experiment_id=experiment_id,
            metadata=metadata,
            model_fingerprint=model_fingerprint,
            dataset_fingerprint=temporal_dataset_fingerprint,
            baseline_threshold=baseline_threshold,
            selected_threshold=selected_threshold,
            baseline_metrics=model_temporal_metrics[BASELINE_OPERATING_POINT],
            tuned_metrics=model_temporal_metrics[TUNED_OPERATING_POINT],
            prediction_path=prediction_path,
            frozen_thresholds_fingerprint=frozen_thresholds_fingerprint,
        )

    temporal_results_df = pd.DataFrame(temporal_rows)
    monthly_results_df = add_monthly_worst_best(pd.DataFrame(monthly_rows))
    bucket_results_df = pd.DataFrame(bucket_rows)
    internal_df = pd.DataFrame(internal_rows)
    external_df = pd.DataFrame(external_rows)
    generalization_df = pd.DataFrame(generalization_rows)

    temporal_results_df.to_csv(TEMPORAL_RESULTS_PATH, index=False)
    monthly_results_df.to_csv(TEMPORAL_MONTHLY_RESULTS_PATH, index=False)
    bucket_results_df.to_csv(TEMPORAL_AGE_BUCKET_RESULTS_PATH, index=False)
    internal_df.to_csv(TEMPORAL_INTERNAL_TEST_COMPARISON_PATH, index=False)
    external_df.to_csv(TEMPORAL_EXTERNAL_COMPARISON_PATH, index=False)
    generalization_df.to_csv(TEMPORAL_GENERALIZATION_RECALL_SUMMARY_PATH, index=False)
    validate_temporal_outputs(temporal_results_df, bucket_results_df, len(temporal_df))
    print(
        f"temporal_generalization: resultados={len(temporal_results_df)} "
        f"arquivo={TEMPORAL_RESULTS_PATH}"
    )
    return temporal_results_df, monthly_results_df, bucket_results_df


def load_and_validate_temporal_features_manifest(temporal_df: pd.DataFrame) -> dict[str, Any]:
    with open(TEMPORAL_FEATURES_MANIFEST_PATH, "r", encoding="utf-8") as file:
        manifest = json.load(file)
    if not manifest.get("validation_passed"):
        raise ValueError("Manifest de features temporais nao validado.")
    if manifest["temporal_dataset_fingerprint"] != artifact_sha256(PHISHTANK_TEMPORAL_RECENT_365D_PATH):
        raise ValueError("Fingerprint temporal em features_manifest diverge do dataset atual.")
    if int(manifest["row_count"]) != len(temporal_df):
        raise ValueError("Manifest de features temporais possui row_count divergente.")
    return manifest


def validate_temporal_lexical_frame(
    lexical_df: pd.DataFrame,
    temporal_df: pd.DataFrame,
) -> None:
    expected_prefix = ["row_id", "url", "label", "verification_time"]
    if lexical_df.columns.tolist()[:4] != expected_prefix:
        raise ValueError("Features lexicais temporais sem prefixo esperado.")
    if lexical_df[LEXICAL_FEATURE_NAMES].columns.tolist() != LEXICAL_FEATURE_NAMES:
        raise ValueError("Features lexicais temporais fora da ordem oficial.")
    if lexical_df["row_id"].astype(int).tolist() != list(range(len(temporal_df))):
        raise ValueError("row_id lexical temporal desalinhado.")
    if lexical_df["url"].tolist() != temporal_df["url"].tolist():
        raise ValueError("URLs lexicais temporais desalinhadas.")
    if lexical_df["label"].astype(int).tolist() != temporal_df["label"].astype(int).tolist():
        raise ValueError("Labels lexicais temporais desalinhados.")
    validate_lexical_features(lexical_df[LEXICAL_FEATURE_NAMES], len(temporal_df))


def build_temporal_predictions(
    temporal_df: pd.DataFrame,
    scores,
    baseline_threshold: float,
    selected_threshold: float,
) -> pd.DataFrame:
    score_array = np.asarray(scores, dtype=float)
    prediction_df = pd.DataFrame(
        {
            "row_id": range(len(temporal_df)),
            "url": temporal_df["url"].tolist(),
            "verification_time": temporal_df["verification_time"].tolist(),
            "temporal_age_days": temporal_df["temporal_age_days"].astype(float).tolist(),
            "label": temporal_df["label"].astype(int).tolist(),
            "score": score_array,
            "baseline_prediction": (score_array >= baseline_threshold).astype(int),
            "tuned_prediction": (score_array >= selected_threshold).astype(int),
            "baseline_threshold": float(baseline_threshold),
            "selected_threshold": float(selected_threshold),
        }
    )
    validate_prediction_alignment(prediction_df, temporal_df)
    return prediction_df


def temporal_metrics(predictions) -> dict[str, Any]:
    values = np.asarray(predictions, dtype=int)
    total = int(len(values))
    tp = int(values.sum())
    fn = int(total - tp)
    recall = float(tp / total) if total else 0.0
    fnr = float(fn / total) if total else 0.0
    positive_prediction_rate = recall
    if not np.isclose(recall + fnr, 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("recall + FNR deve ser 1 no dataset malicious-only.")
    if not np.isclose(positive_prediction_rate, recall, rtol=0.0, atol=1e-12):
        raise ValueError("positive_prediction_rate deve ser igual ao recall.")
    return {
        "recall": recall,
        "fnr": fnr,
        "tp": tp,
        "fn": fn,
        "predicted_positive": tp,
        "predicted_negative": fn,
        "positive_prediction_rate": positive_prediction_rate,
        "target_recall_maintained_temporal": bool(recall >= 0.95),
        "precision": None,
        "f1": None,
        "accuracy": None,
        "average_precision": None,
        "pr_auc": None,
        "not_applicable_reason": METRICS_NOT_APPLICABLE_REASON,
    }


def temporal_result_row(
    experiment_id: str,
    metadata: pd.Series,
    operating_point: str,
    threshold: float,
    threshold_source: str,
    metrics: dict[str, Any],
    inference_time_seconds: float,
    model_fingerprint: str,
    frozen_thresholds_fingerprint: str,
    temporal_dataset_fingerprint: str,
    evaluation_rows: int,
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
        "evaluation_dataset": EVALUATION_DATASET,
        "evaluation_window_days": TEMPORAL_WINDOW_DAYS,
        "evaluation_rows": int(evaluation_rows),
        "recall": float(metrics["recall"]),
        "fnr": float(metrics["fnr"]),
        "tp": int(metrics["tp"]),
        "fn": int(metrics["fn"]),
        "predicted_positive": int(metrics["predicted_positive"]),
        "predicted_negative": int(metrics["predicted_negative"]),
        "positive_prediction_rate": float(metrics["positive_prediction_rate"]),
        "target_recall_maintained_temporal": bool(metrics["target_recall_maintained_temporal"]),
        "precision": metrics["precision"],
        "f1": metrics["f1"],
        "accuracy": metrics["accuracy"],
        "average_precision": metrics["average_precision"],
        "pr_auc": metrics["pr_auc"],
        "not_applicable_reason": metrics["not_applicable_reason"],
        "inference_time_seconds": float(inference_time_seconds),
        "model_fingerprint": model_fingerprint,
        "frozen_thresholds_fingerprint": frozen_thresholds_fingerprint,
        "temporal_dataset_fingerprint": temporal_dataset_fingerprint,
    }


def temporal_monthly_rows(
    metadata: pd.Series,
    operating_point: str,
    threshold: float,
    prediction_df: pd.DataFrame,
    prediction_col: str,
    recent_manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    working_df = prediction_df.copy()
    verification_times = parse_timestamp_series(working_df["verification_time"])
    working_df["year_month"] = verification_times.dt.strftime("%Y-%m")
    window_start = pd.to_datetime(recent_manifest["window_start"], utc=True, errors="raise")
    window_end = pd.to_datetime(recent_manifest["window_end"], utc=True, errors="raise")
    partial_months = partial_month_set(window_start, window_end)
    rows = []
    for year_month, subset in working_df.groupby("year_month", sort=True):
        metrics = temporal_metrics(subset[prediction_col])
        rows.append(
            {
                "model": str(metadata["model"]),
                "representation": str(metadata["representation"]),
                "operating_point": operating_point,
                "year_month": year_month,
                "url_count": int(len(subset)),
                "recall": metrics["recall"],
                "fnr": metrics["fnr"],
                "tp": metrics["tp"],
                "fn": metrics["fn"],
                "threshold": float(threshold),
                "partial_month": bool(year_month in partial_months),
            }
        )
    return rows


def add_monthly_worst_best(monthly_df: pd.DataFrame) -> pd.DataFrame:
    if monthly_df.empty:
        return monthly_df
    output_df = monthly_df.copy()
    for (model, representation, operating_point), subset in output_df.groupby(
        ["model", "representation", "operating_point"]
    ):
        min_recall = float(subset["recall"].min())
        max_recall = float(subset["recall"].max())
        worst = subset.sort_values(["recall", "year_month"], ascending=[True, True]).iloc[0]
        best = subset.sort_values(["recall", "year_month"], ascending=[False, True]).iloc[0]
        mask = (
            (output_df["model"] == model)
            & (output_df["representation"] == representation)
            & (output_df["operating_point"] == operating_point)
        )
        output_df.loc[mask, "worst_month"] = worst["year_month"]
        output_df.loc[mask, "worst_month_url_count"] = int(worst["url_count"])
        output_df.loc[mask, "worst_month_recall"] = float(worst["recall"])
        output_df.loc[mask, "best_month"] = best["year_month"]
        output_df.loc[mask, "best_month_url_count"] = int(best["url_count"])
        output_df.loc[mask, "best_month_recall"] = float(best["recall"])
        output_df.loc[mask, "min_monthly_recall"] = min_recall
        output_df.loc[mask, "max_monthly_recall"] = max_recall
        output_df.loc[mask, "monthly_recall_range"] = max_recall - min_recall
    return output_df


def temporal_age_bucket_rows(
    metadata: pd.Series,
    operating_point: str,
    prediction_df: pd.DataFrame,
    prediction_col: str,
) -> list[dict[str, Any]]:
    rows = []
    assigned_count = 0
    for bucket_name, lower, upper in AGE_BUCKETS:
        if lower == 0.0:
            mask = (prediction_df["temporal_age_days"] >= lower) & (
                prediction_df["temporal_age_days"] <= upper
            )
        else:
            mask = (prediction_df["temporal_age_days"] > lower) & (
                prediction_df["temporal_age_days"] <= upper
            )
        subset = prediction_df.loc[mask]
        assigned_count += int(len(subset))
        metrics = temporal_metrics(subset[prediction_col])
        rows.append(
            {
                "model": str(metadata["model"]),
                "representation": str(metadata["representation"]),
                "operating_point": operating_point,
                "age_bucket": bucket_name,
                "url_count": int(len(subset)),
                "recall": metrics["recall"],
                "fnr": metrics["fnr"],
                "tp": metrics["tp"],
                "fn": metrics["fn"],
            }
        )
    if assigned_count != len(prediction_df):
        raise ValueError("Buckets de idade nao cobrem exatamente o dataset temporal.")
    return rows


def internal_test_vs_temporal_row(
    official_test_df: pd.DataFrame,
    metadata: pd.Series,
    experiment_id: str,
    threshold: float,
    temporal_metrics: dict[str, Any],
) -> dict[str, Any]:
    test_row = tuned_row(official_test_df, experiment_id)
    return {
        "model": str(metadata["model"]),
        "representation": str(metadata["representation"]),
        "threshold": float(threshold),
        "internal_test_recall": float(test_row["recall"]),
        "temporal_recall": float(temporal_metrics["recall"]),
        "recall_delta": float(temporal_metrics["recall"] - test_row["recall"]),
        "internal_test_fnr": float(test_row["fnr"]),
        "temporal_fnr": float(temporal_metrics["fnr"]),
        "fnr_delta": float(temporal_metrics["fnr"] - test_row["fnr"]),
        "target_recall_test": bool(test_row["recall"] >= 0.95),
        "target_recall_temporal": bool(temporal_metrics["recall"] >= 0.95),
    }


def external_vs_temporal_row(
    external_results_df: pd.DataFrame,
    metadata: pd.Series,
    experiment_id: str,
    temporal_metrics: dict[str, Any],
) -> dict[str, Any]:
    external_row = external_tuned_row(external_results_df, experiment_id)
    return {
        "model": str(metadata["model"]),
        "representation": str(metadata["representation"]),
        "external_recall": float(external_row["recall"]),
        "temporal_recall": float(temporal_metrics["recall"]),
        "recall_delta": float(temporal_metrics["recall"] - external_row["recall"]),
        "external_fnr": float(external_row["fnr"]),
        "temporal_fnr": float(temporal_metrics["fnr"]),
        "fnr_delta": float(temporal_metrics["fnr"] - external_row["fnr"]),
    }


def generalization_recall_row(
    threshold_selection_df: pd.DataFrame,
    official_test_df: pd.DataFrame,
    external_results_df: pd.DataFrame,
    metadata: pd.Series,
    experiment_id: str,
    temporal_metrics: dict[str, Any],
) -> dict[str, Any]:
    threshold_row = threshold_metadata(threshold_selection_df, experiment_id)
    test_row = tuned_row(official_test_df, experiment_id)
    external_row = external_tuned_row(external_results_df, experiment_id)
    return {
        "model": str(metadata["model"]),
        "representation": str(metadata["representation"]),
        "validation_recall": float(threshold_row["selected_recall"]),
        "test_recall": float(test_row["recall"]),
        "external_recall": float(external_row["recall"]),
        "temporal_recall": float(temporal_metrics["recall"]),
        "test_fnr": float(test_row["fnr"]),
        "external_fnr": float(external_row["fnr"]),
        "temporal_fnr": float(temporal_metrics["fnr"]),
    }


def save_temporal_experiment_json(
    output_path: Path,
    experiment_id: str,
    metadata: pd.Series,
    model_fingerprint: str,
    dataset_fingerprint: str,
    baseline_threshold: float,
    selected_threshold: float,
    baseline_metrics: dict[str, Any],
    tuned_metrics: dict[str, Any],
    prediction_path: Path,
    frozen_thresholds_fingerprint: str,
) -> None:
    payload = {
        "source_experiment": experiment_id,
        "training_dataset": TRAINING_DATASET,
        "evaluation_dataset": EVALUATION_DATASET,
        "temporal_window_days": TEMPORAL_WINDOW_DAYS,
        "temporal_reference_field": TEMPORAL_REFERENCE_FIELD,
        "score_type": str(metadata["score_type"]),
        "model_fingerprint": model_fingerprint,
        "dataset_fingerprint": dataset_fingerprint,
        "frozen_thresholds_fingerprint": frozen_thresholds_fingerprint,
        "baseline": {
            "threshold": float(baseline_threshold),
            "threshold_operator": THRESHOLD_OPERATOR,
            "metrics": metric_json(baseline_metrics),
        },
        "recall95_tuned": {
            "threshold": float(selected_threshold),
            "threshold_operator": THRESHOLD_OPERATOR,
            "metrics": metric_json(tuned_metrics),
            "target_recall_maintained_temporal": bool(
                tuned_metrics["target_recall_maintained_temporal"]
            ),
        },
        "metrics_applicability": metrics_applicability(),
        "artifacts": {"predictions_path": str(prediction_path)},
        "validation_passed": True,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, ensure_ascii=False)


def metric_json(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "recall": float(metrics["recall"]),
        "fnr": float(metrics["fnr"]),
        "tp": int(metrics["tp"]),
        "fn": int(metrics["fn"]),
        "predicted_positive": int(metrics["predicted_positive"]),
        "predicted_negative": int(metrics["predicted_negative"]),
        "positive_prediction_rate": float(metrics["positive_prediction_rate"]),
        "precision": None,
        "f1": None,
        "accuracy": None,
        "average_precision": None,
        "pr_auc": None,
        "not_applicable_reason": METRICS_NOT_APPLICABLE_REASON,
    }


def metrics_applicability() -> dict[str, Any]:
    return {
        "recall": True,
        "fnr": True,
        "tp": True,
        "fn": True,
        "precision": False,
        "f1": False,
        "accuracy": False,
        "average_precision": False,
        "pr_auc": False,
        "reason": METRICS_NOT_APPLICABLE_REASON,
    }


def partial_month_set(window_start: pd.Timestamp, window_end: pd.Timestamp) -> set[str]:
    partial = set()
    if window_start.day != 1 or window_start.hour != 0 or window_start.minute != 0 or window_start.second != 0:
        partial.add(window_start.strftime("%Y-%m"))
    month_end = window_end + pd.offsets.MonthEnd(0)
    if window_end.normalize() != month_end.normalize() or any(
        [window_end.hour != 23, window_end.minute != 59, window_end.second != 59]
    ):
        partial.add(window_end.strftime("%Y-%m"))
    return partial


def validate_prediction_alignment(
    prediction_df: pd.DataFrame,
    temporal_df: pd.DataFrame,
) -> None:
    if prediction_df["row_id"].tolist() != list(range(len(temporal_df))):
        raise ValueError("row_id temporal desalinhado.")
    for column in ["url", "verification_time", "label"]:
        left = prediction_df[column].astype(str).tolist()
        right = temporal_df[column].astype(str).tolist()
        if left != right:
            raise ValueError(f"Predicoes temporais desalinhadas na coluna {column}.")


def validate_temporal_outputs(
    temporal_results_df: pd.DataFrame,
    bucket_results_df: pd.DataFrame,
    row_count: int,
) -> None:
    if len(temporal_results_df) != 12:
        raise ValueError("temporal_results.csv deve conter 12 resultados.")
    if not np.allclose(
        temporal_results_df["positive_prediction_rate"],
        temporal_results_df["recall"],
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("positive_prediction_rate deve ser igual ao recall.")
    if not np.allclose(
        temporal_results_df["recall"] + temporal_results_df["fnr"],
        1.0,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("recall + fnr deve ser 1.")
    bucket_sums = bucket_results_df.groupby(["model", "representation", "operating_point"])["url_count"].sum()
    if not (bucket_sums == row_count).all():
        raise ValueError("Soma dos buckets nao corresponde ao dataset temporal.")


def load_frozen_thresholds() -> dict[str, dict[str, Any]]:
    with open(FROZEN_THRESHOLDS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def validate_frozen_threshold_fingerprint(
    official_test_df: pd.DataFrame,
    frozen_thresholds_fingerprint: str,
) -> None:
    recorded = set(official_test_df["frozen_thresholds_fingerprint"].astype(str))
    if recorded != {frozen_thresholds_fingerprint}:
        raise ValueError("Fingerprint de frozen_thresholds diverge da Etapa 9.")


def validate_frozen_metadata(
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


def validate_probability_scores(scores) -> None:
    score_array = np.asarray(scores, dtype=float)
    if ((score_array < 0.0) | (score_array > 1.0)).any():
        raise ValueError("Scores probabilisticos fora do intervalo [0, 1].")


def baseline_metadata(model_results_df: pd.DataFrame, experiment_id: str) -> pd.Series:
    rows = model_results_df[model_results_df["experiment_id"] == experiment_id]
    if len(rows) != 1:
        raise ValueError(f"Baseline ausente ou duplicado: {experiment_id}")
    return rows.iloc[0]


def threshold_metadata(threshold_selection_df: pd.DataFrame, experiment_id: str) -> pd.Series:
    rows = threshold_selection_df[
        threshold_selection_df["source_baseline_experiment"] == experiment_id
    ]
    if len(rows) != 1:
        raise ValueError(f"Threshold ausente ou duplicado: {experiment_id}")
    return rows.iloc[0]


def tuned_row(results_df: pd.DataFrame, experiment_id: str) -> pd.Series:
    rows = results_df[
        (results_df["experiment_id"] == experiment_id)
        & (results_df["operating_point"] == TUNED_OPERATING_POINT)
    ]
    if len(rows) != 1:
        raise ValueError(f"Resultado tuned ausente para {experiment_id}")
    return rows.iloc[0]


def external_tuned_row(external_results_df: pd.DataFrame, experiment_id: str) -> pd.Series:
    return tuned_row(external_results_df, experiment_id)


if __name__ == "__main__":
    evaluate_temporal_generalization()
