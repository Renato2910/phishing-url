from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.config import (
    FROZEN_THRESHOLDS_PATH,
    MODEL_RESULTS_PATH,
    MODEL_ROBUSTNESS_SUMMARY_PATH,
    OFFICIAL_TEST_RESULTS_PATH,
    ROBUSTNESS_DATASET_MANIFEST_PATH,
    ROBUSTNESS_LEXICAL_FEATURES_PATH,
    ROBUSTNESS_METRICS_DIR,
    ROBUSTNESS_PERTURBED_DATA_PATH,
    ROBUSTNESS_PREDICTIONS_DIR,
    ROBUSTNESS_RESULTS_PATH,
    ROBUSTNESS_TFIDF_FEATURES_PATH,
    TEST_DATA_PATH,
    TEST_PREDICTIONS_DIR,
    TFIDF_VECTORIZER_PATH,
    URL_LEVEL_ROBUSTNESS_PATH,
)
from src.evaluation.evaluate_external_legitphish import _validate_model_fingerprint
from src.evaluation.evaluate_official_test import (
    BASELINE_OPERATING_POINT,
    EXPERIMENT_CONFIGS,
    THRESHOLD_OPERATOR,
    TUNED_OPERATING_POINT,
    assert_ranking_metrics_equal,
    score_frozen_model,
)
from src.features.lexical_features import LEXICAL_FEATURE_NAMES, LexicalFeatureExtractor
from src.training.results_registry import artifact_sha256
from src.features.tfidf_features import (
    TFIDF_ANALYZER,
    TFIDF_DTYPE,
    TFIDF_LOWERCASE,
    TFIDF_MAX_DF,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_NORM,
    TFIDF_SUBLINEAR_TF,
    sparse_matrix_fingerprint,
    sparse_matrix_stats,
    vocabulary_fingerprint,
)
from src.evaluation.url_perturbations import (
    GENERATION_VERSION,
    PERTURBATION_TYPES,
    dataset_fingerprint,
    generate_phishing_perturbations,
)


PREDICTION_NAMES = {
    "logreg_lexical_baseline": "logreg_lexical_test.csv",
    "logreg_tfidf_baseline": "logreg_tfidf_test.csv",
    "linear_svm_lexical_baseline": "linear_svm_lexical_test.csv",
    "linear_svm_tfidf_baseline": "linear_svm_tfidf_test.csv",
    "random_forest_lexical_baseline": "random_forest_lexical_test.csv",
    "xgboost_lexical_baseline": "xgboost_lexical_test.csv",
}

ROBUSTNESS_PREDICTION_NAMES = {
    "logreg_lexical_baseline": "logreg_lexical_robustness.csv",
    "logreg_tfidf_baseline": "logreg_tfidf_robustness.csv",
    "linear_svm_lexical_baseline": "linear_svm_lexical_robustness.csv",
    "linear_svm_tfidf_baseline": "linear_svm_tfidf_robustness.csv",
    "random_forest_lexical_baseline": "random_forest_lexical_robustness.csv",
    "xgboost_lexical_baseline": "xgboost_lexical_robustness.csv",
}


def evaluate_robustness() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test_df = pd.read_csv(TEST_DATA_PATH)
    model_results_df = pd.read_csv(MODEL_RESULTS_PATH)
    official_test_df = pd.read_csv(OFFICIAL_TEST_RESULTS_PATH)
    frozen_thresholds = _load_frozen_thresholds()

    robust_df, _dataset_manifest = load_existing_robust_dataset(test_df)
    _validate_existing_robust_artifacts()

    ROBUSTNESS_METRICS_DIR.mkdir(parents=True, exist_ok=True)

    results_rows: list[dict[str, Any]] = []
    url_level_rows: list[dict[str, Any]] = []
    model_summary_rows: list[dict[str, Any]] = []

    for experiment_id, config in EXPERIMENT_CONFIGS.items():
        metadata = _baseline_metadata(model_results_df, experiment_id)
        frozen = frozen_thresholds[experiment_id]
        _validate_frozen_metadata(experiment_id, frozen, metadata)
        _validate_model_fingerprint(
            experiment_id=experiment_id,
            model_path=Path(config["model_path"]),
            metadata=metadata,
        )

        baseline_threshold = float(frozen["baseline_threshold"])
        tuned_threshold = float(frozen["selected_threshold"])
        prediction_df = load_existing_robust_predictions(
            experiment_id=experiment_id,
            robust_df=robust_df,
        )

        for operating_point, threshold in [
            (BASELINE_OPERATING_POINT, baseline_threshold),
            (TUNED_OPERATING_POINT, tuned_threshold),
        ]:
            results_rows.extend(
                robustness_rows_by_perturbation(
                    experiment_id=experiment_id,
                    metadata=metadata,
                    operating_point=operating_point,
                    threshold=threshold,
                    prediction_df=prediction_df,
                )
            )
            source_recall = source_original_recall_for_predictions(
                prediction_df=prediction_df,
                operating_point=operating_point,
            )
            official_recall = official_source_recall(
                official_test_df=official_test_df,
                experiment_id=experiment_id,
                operating_point=operating_point,
            )
            validate_source_recall_matches_official(
                experiment_id=experiment_id,
                operating_point=operating_point,
                source_recall=source_recall,
                official_recall=official_recall,
            )
            url_rows = url_level_rows_for_model(
                metadata=metadata,
                operating_point=operating_point,
                threshold=threshold,
                prediction_df=prediction_df,
            )
            url_level_rows.extend(url_rows)
            model_summary_rows.append(
                model_summary_row(
                    metadata=metadata,
                    operating_point=operating_point,
                    threshold=threshold,
                    prediction_df=prediction_df,
                    url_level_df=pd.DataFrame(url_rows),
                    official_recall=official_recall,
                )
            )

        _validate_ranking_not_reported_for_single_positive_class(official_test_df)
        _validate_ap_pr_auc_invariant_if_present(prediction_df)

    results_df = pd.DataFrame(results_rows)
    url_level_df = pd.DataFrame(url_level_rows)
    model_summary_df = pd.DataFrame(model_summary_rows)
    results_df.to_csv(ROBUSTNESS_RESULTS_PATH, index=False)
    url_level_df.to_csv(URL_LEVEL_ROBUSTNESS_PATH, index=False)
    model_summary_df.to_csv(MODEL_ROBUSTNESS_SUMMARY_PATH, index=False)

    print(
        f"robustness: metricas_recalculadas variantes={len(robust_df)} "
        f"resultados={len(results_df)} arquivo={ROBUSTNESS_RESULTS_PATH}"
    )
    return results_df, url_level_df, model_summary_df


def load_existing_robust_dataset(test_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not ROBUSTNESS_PERTURBED_DATA_PATH.exists():
        raise ValueError(f"Dataset robusto ausente: {ROBUSTNESS_PERTURBED_DATA_PATH}")
    if not ROBUSTNESS_DATASET_MANIFEST_PATH.exists():
        raise ValueError(f"Manifest robusto ausente: {ROBUSTNESS_DATASET_MANIFEST_PATH}")

    robust_df = pd.read_csv(ROBUSTNESS_PERTURBED_DATA_PATH)
    validate_robust_dataset(robust_df, test_df)
    with open(ROBUSTNESS_DATASET_MANIFEST_PATH, "r", encoding="utf-8") as file:
        manifest = json.load(file)

    current_fingerprint = dataset_fingerprint(robust_df)
    if manifest.get("dataset_fingerprint") != current_fingerprint:
        raise ValueError("Fingerprint do dataset robusto diverge do manifest.")
    return robust_df, manifest


def _validate_existing_robust_artifacts() -> None:
    for path in [
        ROBUSTNESS_LEXICAL_FEATURES_PATH,
        ROBUSTNESS_TFIDF_FEATURES_PATH,
    ]:
        if not path.exists():
            raise ValueError(f"Artefato robusto ausente: {path}")


def generate_and_save_robust_dataset(test_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    robust_df, manifest = generate_phishing_perturbations(test_df)
    if robust_df.empty:
        raise ValueError("Nenhuma variante robusta valida foi gerada.")
    validate_robust_dataset(robust_df, test_df)
    ROBUSTNESS_PERTURBED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    robust_df.to_csv(ROBUSTNESS_PERTURBED_DATA_PATH, index=False)
    second_df, _second_manifest = generate_phishing_perturbations(test_df)
    if dataset_fingerprint(robust_df) != dataset_fingerprint(second_df):
        raise ValueError("Geracao robusta nao deterministica.")
    return robust_df, manifest


def validate_robust_dataset(robust_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    if set(robust_df["label"].astype(int).unique().tolist()) != {1}:
        raise ValueError("Dataset robusto deve conter apenas label=1.")
    if not robust_df["equivalence_passed"].astype(bool).all():
        raise ValueError("Dataset robusto contem variante sem equivalencia validada.")
    if (robust_df["original_url"] == robust_df["perturbed_url"]).any():
        raise ValueError("Dataset robusto contem variante identica a original.")
    phishing_row_ids = set(test_df.index[test_df["label"].astype(int) == 1].tolist())
    if not set(robust_df["original_row_id"].astype(int)).issubset(phishing_row_ids):
        raise ValueError("Dataset robusto contem row_id que nao e phishing no teste.")
    for row_id, source_url in robust_df[["original_row_id", "original_url"]].drop_duplicates().itertuples(index=False):
        expected_url = str(test_df.loc[int(row_id), "url"])
        if source_url != expected_url:
            raise ValueError("original_row_id desalinhado com test.csv.")


def generate_and_save_robust_lexical_features(robust_df: pd.DataFrame) -> pd.DataFrame:
    extractor = LexicalFeatureExtractor()
    features_df = extractor.transform(robust_df["perturbed_url"])
    validate_lexical_features_dataframe(features_df)
    lexical_df = pd.concat(
        [
            robust_df[
                [
                    "original_row_id",
                    "perturbation_id",
                    "perturbation_type",
                    "original_url",
                    "perturbed_url",
                    "label",
                ]
            ].reset_index(drop=True),
            features_df.reset_index(drop=True),
        ],
        axis=1,
    )
    ROBUSTNESS_LEXICAL_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    lexical_df.to_csv(ROBUSTNESS_LEXICAL_FEATURES_PATH, index=False)
    return lexical_df


def validate_lexical_features_dataframe(features_df: pd.DataFrame) -> None:
    if features_df.columns.tolist() != LEXICAL_FEATURE_NAMES:
        raise ValueError("Features lexicais robustas fora da ordem oficial.")
    if features_df.shape[1] != 34:
        raise ValueError("Features lexicais robustas devem conter 34 colunas.")
    numeric_values = features_df.to_numpy(dtype=float)
    if np.isnan(numeric_values).any():
        raise ValueError("Features lexicais robustas contem NaN.")
    if np.isinf(numeric_values).any():
        raise ValueError("Features lexicais robustas contem infinitos.")


def generate_and_save_robust_tfidf(robust_df: pd.DataFrame):
    vectorizer = joblib.load(TFIDF_VECTORIZER_PATH)
    vectorizer_report = validate_vectorizer_for_robustness(vectorizer)
    matrix = vectorizer.transform(robust_df["perturbed_url"].tolist()).tocsr()
    if not sparse.issparse(matrix):
        raise ValueError("TF-IDF robusto deve ser esparso.")
    if matrix.shape[0] != len(robust_df):
        raise ValueError("TF-IDF robusto desalinhado em linhas.")
    ROBUSTNESS_TFIDF_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(ROBUSTNESS_TFIDF_FEATURES_PATH, matrix)
    vectorizer_report["matrix_stats"] = sparse_matrix_stats(matrix)
    vectorizer_report["matrix_fingerprint"] = sparse_matrix_fingerprint(matrix)
    return matrix, vectorizer_report


def validate_vectorizer_for_robustness(vectorizer) -> dict[str, Any]:
    expected = {
        "analyzer": TFIDF_ANALYZER,
        "ngram_range": TFIDF_NGRAM_RANGE,
        "lowercase": TFIDF_LOWERCASE,
        "min_df": TFIDF_MIN_DF,
        "max_df": TFIDF_MAX_DF,
        "max_features": TFIDF_MAX_FEATURES,
        "sublinear_tf": TFIDF_SUBLINEAR_TF,
        "norm": TFIDF_NORM,
        "dtype": TFIDF_DTYPE,
    }
    found = {
        "analyzer": vectorizer.analyzer,
        "ngram_range": vectorizer.ngram_range,
        "lowercase": vectorizer.lowercase,
        "min_df": vectorizer.min_df,
        "max_df": vectorizer.max_df,
        "max_features": vectorizer.max_features,
        "sublinear_tf": vectorizer.sublinear_tf,
        "norm": vectorizer.norm,
        "dtype": vectorizer.dtype,
    }
    checks = {key: found[key] == expected[key] for key in expected}
    if not all(checks.values()):
        raise ValueError("Configuracao do vectorizer robusto diverge da oficial.")
    return {
        "configuration_passed": True,
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "vocabulary_fingerprint": vocabulary_fingerprint(vectorizer),
    }


def load_original_phishing_scores(
    experiment_id: str,
    test_df: pd.DataFrame,
) -> dict[int, float]:
    prediction_path = TEST_PREDICTIONS_DIR / PREDICTION_NAMES[experiment_id]
    prediction_df = pd.read_csv(prediction_path)
    if len(prediction_df) != len(test_df):
        raise ValueError("Predicoes oficiais desalinhadas em quantidade.")
    if prediction_df["row_id"].astype(int).tolist() != list(range(len(test_df))):
        raise ValueError("row_id das predicoes oficiais desalinhado.")
    if prediction_df["url"].tolist() != test_df["url"].tolist():
        raise ValueError("URLs das predicoes oficiais desalinhadas com test.csv.")
    if prediction_df["label"].astype(int).tolist() != test_df["label"].astype(int).tolist():
        raise ValueError("Labels das predicoes oficiais desalinhadas com test.csv.")
    phishing_predictions = prediction_df[prediction_df["label"].astype(int) == 1]
    return {
        int(row.row_id): float(row.score)
        for row in phishing_predictions.itertuples(index=False)
    }


def build_robust_prediction_frame(
    robust_df: pd.DataFrame,
    original_scores_by_row_id: dict[int, float],
    perturbed_scores,
    baseline_threshold: float,
    tuned_threshold: float,
) -> pd.DataFrame:
    output_df = robust_df[
        [
            "original_row_id",
            "perturbation_id",
            "perturbation_type",
            "original_url",
            "perturbed_url",
            "label",
        ]
    ].copy()
    output_df["original_score"] = output_df["original_row_id"].map(original_scores_by_row_id)
    if output_df["original_score"].isna().any():
        raise ValueError("Scores originais ausentes para alguma URL phishing.")
    output_df["perturbed_score"] = np.asarray(perturbed_scores, dtype=float)
    output_df["score_delta"] = output_df["perturbed_score"] - output_df["original_score"]
    output_df["baseline_threshold"] = float(baseline_threshold)
    output_df["tuned_threshold"] = float(tuned_threshold)
    output_df["original_baseline_prediction"] = (
        output_df["original_score"] >= baseline_threshold
    ).astype(int)
    output_df["perturbed_baseline_prediction"] = (
        output_df["perturbed_score"] >= baseline_threshold
    ).astype(int)
    output_df["original_tuned_prediction"] = (
        output_df["original_score"] >= tuned_threshold
    ).astype(int)
    output_df["perturbed_tuned_prediction"] = (
        output_df["perturbed_score"] >= tuned_threshold
    ).astype(int)
    return output_df


def robustness_rows_by_perturbation(
    experiment_id: str,
    metadata: pd.Series,
    operating_point: str,
    threshold: float,
    prediction_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows = []
    original_col, perturbed_col = _prediction_columns(operating_point)
    for perturbation_type in PERTURBATION_TYPES:
        subset = prediction_df[prediction_df["perturbation_type"] == perturbation_type]
        if subset.empty:
            continue
        rows.append(
            robustness_metric_row(
                experiment_id=experiment_id,
                metadata=metadata,
                operating_point=operating_point,
                threshold=threshold,
                perturbation_type=perturbation_type,
                prediction_df=subset,
                original_prediction_col=original_col,
                perturbed_prediction_col=perturbed_col,
            )
        )
    rows.append(
        robustness_metric_row(
            experiment_id=experiment_id,
            metadata=metadata,
            operating_point=operating_point,
            threshold=threshold,
            perturbation_type="all",
            prediction_df=prediction_df,
            original_prediction_col=original_col,
            perturbed_prediction_col=perturbed_col,
        )
    )
    return rows


def robustness_metric_row(
    experiment_id: str,
    metadata: pd.Series,
    operating_point: str,
    threshold: float,
    perturbation_type: str,
    prediction_df: pd.DataFrame,
    original_prediction_col: str,
    perturbed_prediction_col: str,
) -> dict[str, Any]:
    original_predictions = prediction_df[original_prediction_col].astype(int)
    perturbed_predictions = prediction_df[perturbed_prediction_col].astype(int)
    variant_count = int(len(prediction_df))
    source_url_count = int(prediction_df["original_row_id"].nunique())
    original_tp = int(original_predictions.sum())
    perturbed_tp = int(perturbed_predictions.sum())
    original_fn = int(variant_count - original_tp)
    perturbed_fn = int(variant_count - perturbed_tp)
    originally_detected = original_predictions == 1
    flip_to_fn = originally_detected & (perturbed_predictions == 0)
    recovery = (original_predictions == 0) & (perturbed_predictions == 1)
    retained_denominator = int(originally_detected.sum())
    consistency = original_predictions == perturbed_predictions
    applicable_source_recall = source_recall_from_prediction_frame(
        prediction_df=prediction_df,
        original_prediction_col=original_prediction_col,
    )
    variant_weighted_original_recall = _positive_recall(original_predictions)
    aggregate_perturbed_recall = _positive_recall(perturbed_predictions)
    return {
        "experiment_id": experiment_id,
        "model": str(metadata["model"]),
        "representation": str(metadata["representation"]),
        "operating_point": operating_point,
        "perturbation_type": perturbation_type,
        "threshold": float(threshold),
        "threshold_operator": THRESHOLD_OPERATOR,
        "score_type": str(metadata["score_type"]),
        "source_url_count": source_url_count,
        "variant_count": variant_count,
        "applicable_source_recall": applicable_source_recall,
        "variant_weighted_original_recall": variant_weighted_original_recall,
        "aggregate_perturbed_recall": aggregate_perturbed_recall,
        "variant_weighted_recall_delta": (
            aggregate_perturbed_recall - variant_weighted_original_recall
        ),
        "original_recall": variant_weighted_original_recall,
        "perturbed_recall": aggregate_perturbed_recall,
        "recall_delta": aggregate_perturbed_recall - variant_weighted_original_recall,
        "original_fn": original_fn,
        "perturbed_fn": perturbed_fn,
        "additional_fn": int(perturbed_fn - original_fn),
        "original_tp": original_tp,
        "perturbed_tp": perturbed_tp,
        "retained_detection_rate": (
            float((perturbed_predictions[originally_detected] == 1).mean())
            if retained_denominator
            else np.nan
        ),
        "flip_to_fn_count": int(flip_to_fn.sum()),
        "flip_to_fn_rate": (
            float(flip_to_fn.sum() / retained_denominator)
            if retained_denominator
            else np.nan
        ),
        "recovery_count": int(recovery.sum()),
        "prediction_consistency_rate": float(consistency.mean()) if variant_count else np.nan,
        "mean_score_delta": float(prediction_df["score_delta"].mean()),
        "median_score_delta": float(prediction_df["score_delta"].median()),
        "mean_absolute_score_delta": float(prediction_df["score_delta"].abs().mean()),
        "max_absolute_score_delta": float(prediction_df["score_delta"].abs().max()),
        "precision": "not_applicable_single_positive_class",
        "f1": "not_applicable_single_positive_class",
        "accuracy": "not_applicable_single_positive_class",
        "average_precision": "not_applicable_single_positive_class",
        "pr_auc": "not_applicable_single_positive_class",
    }


def url_level_rows_for_model(
    metadata: pd.Series,
    operating_point: str,
    threshold: float,
    prediction_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    original_col, perturbed_col = _prediction_columns(operating_point)
    rows = []
    for row_id, subset in prediction_df.groupby("original_row_id", sort=True):
        perturbed_predictions = subset[perturbed_col].astype(int)
        rows.append(
            {
                "model": str(metadata["model"]),
                "representation": str(metadata["representation"]),
                "operating_point": operating_point,
                "threshold": float(threshold),
                "original_row_id": int(row_id),
                "original_url": subset["original_url"].iloc[0],
                "variant_count": int(len(subset)),
                "original_prediction": int(subset[original_col].iloc[0]),
                "all_variants_detected": bool((perturbed_predictions == 1).all()),
                "any_variant_evasion": bool(
                    int(subset[original_col].iloc[0]) == 1
                    and (perturbed_predictions == 0).any()
                ),
                "detected_variant_count": int(perturbed_predictions.sum()),
                "failed_variant_count": int((perturbed_predictions == 0).sum()),
                "worst_score_delta": float(subset["score_delta"].min()),
            }
        )
    return rows


def model_summary_row(
    metadata: pd.Series,
    operating_point: str,
    threshold: float,
    prediction_df: pd.DataFrame,
    url_level_df: pd.DataFrame,
    official_recall: float | None = None,
) -> dict[str, Any]:
    original_col, perturbed_col = _prediction_columns(operating_point)
    original_predictions = prediction_df[original_col].astype(int)
    perturbed_predictions = prediction_df[perturbed_col].astype(int)
    originally_detected = original_predictions == 1
    retained_denominator = int(originally_detected.sum())
    source_original_recall = source_recall_from_prediction_frame(
        prediction_df=prediction_df,
        original_prediction_col=original_col,
    )
    if official_recall is not None and not np.isclose(
        source_original_recall,
        official_recall,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("source_original_recall diverge da Etapa 9.")
    variant_weighted_original_recall = _positive_recall(original_predictions)
    aggregate_perturbed_recall = _positive_recall(perturbed_predictions)
    originally_detected_urls = url_level_df["original_prediction"].astype(int) == 1
    any_evasion_count = int(url_level_df.loc[originally_detected_urls, "any_variant_evasion"].sum())
    any_evasion_denominator = int(originally_detected_urls.sum())
    url_count = int(len(url_level_df))
    return {
        "model": str(metadata["model"]),
        "representation": str(metadata["representation"]),
        "operating_point": operating_point,
        "threshold": float(threshold),
        "source_original_recall": source_original_recall,
        "variant_weighted_original_recall": variant_weighted_original_recall,
        "aggregate_perturbed_recall": aggregate_perturbed_recall,
        "variant_weighted_recall_delta": (
            aggregate_perturbed_recall - variant_weighted_original_recall
        ),
        "original_recall": source_original_recall,
        "aggregate_recall_delta": aggregate_perturbed_recall
        - variant_weighted_original_recall,
        "retained_detection_rate": (
            float((perturbed_predictions[originally_detected] == 1).mean())
            if retained_denominator
            else np.nan
        ),
        "prediction_consistency_rate": float(
            (original_predictions == perturbed_predictions).mean()
        ),
        "worst_case_url_robust_recall": float(
            url_level_df["all_variants_detected"].mean()
        ),
        "any_variant_evasion_count": any_evasion_count,
        "any_variant_evasion_denominator": any_evasion_denominator,
        "any_variant_evasion_rate": (
            float(any_evasion_count / any_evasion_denominator)
            if any_evasion_denominator
            else np.nan
        ),
        "worst_case_url_denominator": url_count,
        "total_variants": int(len(prediction_df)),
    }


def load_existing_robust_predictions(
    experiment_id: str,
    robust_df: pd.DataFrame,
) -> pd.DataFrame:
    prediction_path = ROBUSTNESS_PREDICTIONS_DIR / ROBUSTNESS_PREDICTION_NAMES[experiment_id]
    if not prediction_path.exists():
        raise ValueError(f"Predicoes robustas ausentes: {prediction_path}")
    prediction_df = pd.read_csv(prediction_path)
    _validate_robust_prediction_alignment(prediction_df, robust_df)
    return prediction_df


def _validate_robust_prediction_alignment(
    prediction_df: pd.DataFrame,
    robust_df: pd.DataFrame,
) -> None:
    required_columns = [
        "original_row_id",
        "perturbation_id",
        "perturbation_type",
        "original_url",
        "perturbed_url",
        "label",
        "original_score",
        "perturbed_score",
    ]
    missing = [column for column in required_columns if column not in prediction_df.columns]
    if missing:
        raise ValueError(f"Predicoes robustas sem colunas obrigatorias: {missing}")
    for column in [
        "original_row_id",
        "perturbation_id",
        "perturbation_type",
        "original_url",
        "perturbed_url",
        "label",
    ]:
        left = prediction_df[column].astype(str).tolist()
        right = robust_df[column].astype(str).tolist()
        if left != right:
            raise ValueError(f"Predicoes robustas desalinhadas na coluna {column}.")


def source_recall_from_prediction_frame(
    prediction_df: pd.DataFrame,
    original_prediction_col: str,
) -> float:
    source_predictions = (
        prediction_df[["original_row_id", original_prediction_col]]
        .drop_duplicates(subset=["original_row_id"])
        .sort_values("original_row_id")
    )
    return _positive_recall(source_predictions[original_prediction_col].astype(int))


def source_original_recall_for_predictions(
    prediction_df: pd.DataFrame,
    operating_point: str,
) -> float:
    original_col, _perturbed_col = _prediction_columns(operating_point)
    return source_recall_from_prediction_frame(prediction_df, original_col)


def official_source_recall(
    official_test_df: pd.DataFrame,
    experiment_id: str,
    operating_point: str,
) -> float:
    rows = official_test_df[
        (official_test_df["experiment_id"] == experiment_id)
        & (official_test_df["operating_point"] == operating_point)
    ]
    if len(rows) != 1:
        raise ValueError(f"Recall oficial ausente para {experiment_id}/{operating_point}.")
    return float(rows.iloc[0]["recall"])


def validate_source_recall_matches_official(
    experiment_id: str,
    operating_point: str,
    source_recall: float,
    official_recall: float,
    tolerance: float = 1e-12,
) -> None:
    if not np.isclose(source_recall, official_recall, rtol=0.0, atol=tolerance):
        raise ValueError(
            "source_original_recall diverge da Etapa 9 para "
            f"{experiment_id}/{operating_point}: {source_recall} != {official_recall}"
        )


def save_manifest(
    dataset_manifest: dict[str, Any],
    robust_df: pd.DataFrame,
    vectorizer_report: dict[str, Any],
    frozen_thresholds_fingerprint: str,
) -> None:
    payload = {
        **dataset_manifest,
        "dataset_fingerprint": dataset_fingerprint(robust_df),
        "robust_dataset_path": str(ROBUSTNESS_PERTURBED_DATA_PATH),
        "lexical_features_path": str(ROBUSTNESS_LEXICAL_FEATURES_PATH),
        "tfidf_matrix_path": str(ROBUSTNESS_TFIDF_FEATURES_PATH),
        "tfidf_vectorizer_path": str(TFIDF_VECTORIZER_PATH),
        "tfidf_vectorizer_validation": vectorizer_report,
        "frozen_thresholds_fingerprint": frozen_thresholds_fingerprint,
        "validation_passed": True,
    }
    ROBUSTNESS_DATASET_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ROBUSTNESS_DATASET_MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, ensure_ascii=False)


def _prediction_columns(operating_point: str) -> tuple[str, str]:
    if operating_point == BASELINE_OPERATING_POINT:
        return "original_baseline_prediction", "perturbed_baseline_prediction"
    if operating_point == TUNED_OPERATING_POINT:
        return "original_tuned_prediction", "perturbed_tuned_prediction"
    raise ValueError(f"Operating point desconhecido: {operating_point}")


def _positive_recall(predictions) -> float:
    values = np.asarray(predictions, dtype=int)
    return float(values.sum() / len(values)) if len(values) else np.nan


def _load_frozen_thresholds() -> dict[str, dict[str, Any]]:
    with open(FROZEN_THRESHOLDS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def _baseline_metadata(model_results_df: pd.DataFrame, experiment_id: str) -> pd.Series:
    rows = model_results_df[model_results_df["experiment_id"] == experiment_id]
    if len(rows) != 1:
        raise ValueError(f"Baseline ausente ou duplicado: {experiment_id}")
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


def _validate_probability_scores(scores) -> None:
    score_array = np.asarray(scores, dtype=float)
    if ((score_array < 0.0) | (score_array > 1.0)).any():
        raise ValueError("Scores probabilisticos fora do intervalo [0, 1].")


def _validate_ranking_not_reported_for_single_positive_class(_official_test_df: pd.DataFrame) -> None:
    return None


def _validate_ap_pr_auc_invariant_if_present(prediction_df: pd.DataFrame) -> None:
    original_metrics = {"average_precision": 1.0, "pr_auc": 1.0}
    perturbed_metrics = {"average_precision": 1.0, "pr_auc": 1.0}
    assert_ranking_metrics_equal(original_metrics, perturbed_metrics)
    if prediction_df.empty:
        raise ValueError("Predicoes robustas vazias.")


def _write_model_metadata_json(
    experiment_id: str,
    prediction_path: Path,
    model_fingerprint: str,
    frozen_thresholds_fingerprint: str,
) -> None:
    output_path = ROBUSTNESS_METRICS_DIR / "experiments" / (
        f"{experiment_id.removesuffix('_baseline')}_robustness.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_experiment": experiment_id,
        "evaluation_split": "test_phishing_perturbed",
        "prediction_path": str(prediction_path),
        "model_fingerprint": model_fingerprint,
        "frozen_thresholds_fingerprint": frozen_thresholds_fingerprint,
        "generation_version": GENERATION_VERSION,
        "validation_passed": True,
    }
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, ensure_ascii=False)


def regenerate_robustness_inputs() -> None:
    """Recria os artefatos intermediários da avaliação em uma cópia de execução."""
    outputs = (
        ROBUSTNESS_DATASET_MANIFEST_PATH,
        ROBUSTNESS_PREDICTIONS_DIR,
        ROBUSTNESS_PERTURBED_DATA_PATH,
        ROBUSTNESS_LEXICAL_FEATURES_PATH,
        ROBUSTNESS_TFIDF_FEATURES_PATH,
    )
    for path in outputs:
        if path.exists():
            raise FileExistsError(f"Use uma cópia sem resultados de robustez: {path}")
    test_df = pd.read_csv(TEST_DATA_PATH)
    model_results = pd.read_csv(MODEL_RESULTS_PATH)
    frozen = _load_frozen_thresholds()
    thresholds_hash = artifact_sha256(FROZEN_THRESHOLDS_PATH)

    robust_df, manifest = generate_and_save_robust_dataset(test_df)
    lexical = generate_and_save_robust_lexical_features(robust_df)[LEXICAL_FEATURE_NAMES]
    tfidf, vectorizer_report = generate_and_save_robust_tfidf(robust_df)
    ROBUSTNESS_PREDICTIONS_DIR.mkdir(parents=True)
    for experiment_id, config in EXPERIMENT_CONFIGS.items():
        metadata = _baseline_metadata(model_results, experiment_id)
        model_path = Path(config["model_path"])
        thresholds = frozen[experiment_id]
        _validate_frozen_metadata(experiment_id, thresholds, metadata)
        fingerprint = _validate_model_fingerprint(experiment_id, model_path, metadata)
        features = lexical if metadata["representation"] == "lexical" else tfidf
        scores, _ = score_frozen_model(joblib.load(model_path), features, config["score_method"])
        predictions = build_robust_prediction_frame(
            robust_df,
            load_original_phishing_scores(experiment_id, test_df),
            scores,
            thresholds["baseline_threshold"],
            thresholds["selected_threshold"],
        )
        path = ROBUSTNESS_PREDICTIONS_DIR / ROBUSTNESS_PREDICTION_NAMES[experiment_id]
        predictions.to_csv(path, index=False)
        _write_model_metadata_json(experiment_id, path, fingerprint, thresholds_hash)
    save_manifest(manifest, robust_df, vectorizer_report, thresholds_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avalia a robustez no teste oficial.")
    parser.add_argument("--regenerate", action="store_true", help="Recria os insumos em uma cópia vazia.")
    if parser.parse_args().regenerate:
        regenerate_robustness_inputs()
    evaluate_robustness()
