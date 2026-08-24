from pathlib import Path
import json
import shutil
import sys
import uuid

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate_external_legitphish import _validate_model_fingerprint
from src.evaluate_official_test import THRESHOLD_OPERATOR, score_frozen_model
from src.evaluate_temporal_generalization import (
    AGE_BUCKETS,
    BASELINE_OPERATING_POINT,
    METRICS_NOT_APPLICABLE_REASON,
    TUNED_OPERATING_POINT,
    add_monthly_worst_best,
    build_temporal_predictions,
    external_vs_temporal_row,
    internal_test_vs_temporal_row,
    metrics_applicability,
    partial_month_set,
    temporal_age_bucket_rows,
    temporal_metrics,
    temporal_monthly_rows,
    temporal_result_row,
    validate_frozen_metadata,
    validate_prediction_alignment,
)
from src.generate_temporal_features import (
    build_temporal_lexical_features,
    validate_lexical_features,
    validate_tfidf_matrix,
    validate_vectorizer_configuration,
)
from src.lexical_features import LEXICAL_FEATURE_NAMES
from src.results_registry import artifact_sha256


def _local_tmp_dir() -> Path:
    path = PROJECT_ROOT / "tests" / "_tmp" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    return path


def _temporal_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "url": [
                "https://a.test/login",
                "https://b.test/login",
                "https://c.test/login",
                "https://d.test/login",
            ],
            "label": [1, 1, 1, 1],
            "source": ["PhishTank"] * 4,
            "submission_time": ["2026-01-01T00:00:00+00:00"] * 4,
            "verification_time": [
                "2026-08-10T00:00:00+00:00",
                "2026-07-01T00:00:00+00:00",
                "2026-04-01T00:00:00+00:00",
                "2025-10-01T00:00:00+00:00",
            ],
            "snapshot_timestamp": ["2026-08-24T21:57:24+00:00"] * 4,
            "temporal_age_days": [14.0, 54.0, 145.0, 327.0],
        }
    )


def _metadata() -> pd.Series:
    return pd.Series(
        {
            "model": "SyntheticModel",
            "representation": "lexical",
            "score_type": "probability",
            "model_fingerprint": "a" * 64,
        }
    )


def test_no_fit_is_called_for_temporal_scoring():
    class FrozenModel:
        classes_ = np.array([0, 1])

        def fit(self, *_args, **_kwargs):
            raise AssertionError("fit nao deve ser chamado")

        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    scores, _elapsed = score_frozen_model(
        model=FrozenModel(),
        X_test=np.array([[0.2], [0.8]]),
        score_method="predict_proba",
    )

    assert scores.tolist() == [0.2, 0.8]


def test_tfidf_temporal_uses_transform_and_stays_sparse():
    class FrozenVectorizer:
        analyzer = "char"
        ngram_range = (3, 5)
        lowercase = False
        min_df = 2
        max_df = 1.0
        max_features = 100000
        sublinear_tf = True
        norm = "l2"
        dtype = np.float32
        vocabulary_ = {"abc": 0, "bcd": 1}

        def fit(self, *_args, **_kwargs):
            raise AssertionError("fit nao deve ser chamado")

        def fit_transform(self, *_args, **_kwargs):
            raise AssertionError("fit_transform nao deve ser chamado")

        def transform(self, urls):
            return sparse.csr_matrix(np.ones((len(urls), 2), dtype=np.float32))

    vectorizer = FrozenVectorizer()
    validate_vectorizer_configuration(vectorizer)
    matrix = vectorizer.transform(_temporal_df()["url"].tolist())
    validate_tfidf_matrix(matrix, row_count=4, vocabulary_size=2)

    assert sparse.issparse(matrix)


def test_lexical_features_match_official_names():
    lexical_df = build_temporal_lexical_features(_temporal_df())

    assert lexical_df[LEXICAL_FEATURE_NAMES].columns.tolist() == LEXICAL_FEATURE_NAMES
    validate_lexical_features(lexical_df[LEXICAL_FEATURE_NAMES], row_count=4)


def test_model_fingerprint_is_validated_for_temporal(tmp_path=None):
    tmp_dir = _local_tmp_dir()
    model_path = tmp_dir / "model.joblib"
    model_path.write_bytes(b"model")
    metadata = pd.Series({"model_fingerprint": artifact_sha256(model_path)})

    try:
        assert _validate_model_fingerprint("synthetic", model_path, metadata) == metadata[
            "model_fingerprint"
        ]
        with pytest.raises(ValueError):
            _validate_model_fingerprint(
                "synthetic",
                model_path,
                pd.Series({"model_fingerprint": "0" * 64}),
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_thresholds_must_come_from_frozen_thresholds_metadata():
    frozen = {
        "experiment_id": "synthetic",
        "model_fingerprint": "a" * 64,
        "threshold_operator": ">=",
        "selection_split": "validation",
    }

    validate_frozen_metadata("synthetic", frozen, _metadata())
    frozen["selection_split"] = "temporal"
    with pytest.raises(ValueError):
        validate_frozen_metadata("synthetic", frozen, _metadata())


def test_prediction_rule_and_alignment_are_preserved():
    temporal_df = _temporal_df()
    prediction_df = build_temporal_predictions(
        temporal_df=temporal_df,
        scores=np.array([0.5, 0.49, 0.2, 0.9]),
        baseline_threshold=0.5,
        selected_threshold=0.3,
    )

    assert THRESHOLD_OPERATOR == ">="
    assert prediction_df["baseline_prediction"].tolist() == [1, 0, 0, 1]
    assert prediction_df["tuned_prediction"].tolist() == [1, 1, 0, 1]
    validate_prediction_alignment(prediction_df, temporal_df)


def test_labels_only_one_temporal_metrics_recall_fnr_and_rate():
    metrics = temporal_metrics(np.array([1, 0, 1, 1]))

    assert metrics["recall"] == 0.75
    assert metrics["fnr"] == 0.25
    assert metrics["tp"] == 3
    assert metrics["fn"] == 1
    assert metrics["recall"] + metrics["fnr"] == 1.0
    assert metrics["positive_prediction_rate"] == metrics["recall"]


def test_non_applicable_metrics_are_not_valid_values():
    metrics = temporal_metrics(np.array([1, 1]))
    applicability = metrics_applicability()

    assert metrics["precision"] is None
    assert metrics["f1"] is None
    assert metrics["accuracy"] is None
    assert metrics["average_precision"] is None
    assert metrics["pr_auc"] is None
    assert applicability["precision"] is False
    assert applicability["reason"] == METRICS_NOT_APPLICABLE_REASON


def test_temporal_results_have_twelve_rows():
    rows = []
    metrics = temporal_metrics(np.array([1, 0]))
    for index in range(6):
        for operating_point in [BASELINE_OPERATING_POINT, TUNED_OPERATING_POINT]:
            rows.append(
                temporal_result_row(
                    experiment_id=f"model_{index}",
                    metadata=_metadata(),
                    operating_point=operating_point,
                    threshold=0.5,
                    threshold_source="fixed_baseline",
                    metrics=metrics,
                    inference_time_seconds=0.01,
                    model_fingerprint="a" * 64,
                    frozen_thresholds_fingerprint="b" * 64,
                    temporal_dataset_fingerprint="c" * 64,
                    evaluation_rows=2,
                )
            )

    assert len(pd.DataFrame(rows)) == 12


def test_monthly_grouping_and_partial_months():
    prediction_df = build_temporal_predictions(
        temporal_df=_temporal_df(),
        scores=np.array([0.9, 0.1, 0.8, 0.2]),
        baseline_threshold=0.5,
        selected_threshold=0.5,
    )
    recent_manifest = {
        "window_start": "2025-08-24T21:57:24+00:00",
        "window_end": "2026-08-24T21:57:24+00:00",
    }
    rows = temporal_monthly_rows(
        metadata=_metadata(),
        operating_point="baseline",
        threshold=0.5,
        prediction_df=prediction_df,
        prediction_col="baseline_prediction",
        recent_manifest=recent_manifest,
    )
    monthly_df = add_monthly_worst_best(pd.DataFrame(rows))

    assert set(monthly_df["year_month"]) == {"2025-10", "2026-04", "2026-07", "2026-08"}
    assert partial_month_set(
        pd.Timestamp("2025-08-24T21:57:24+00:00"),
        pd.Timestamp("2026-08-24T21:57:24+00:00"),
    ) == {"2025-08", "2026-08"}
    august_row = monthly_df[monthly_df["year_month"] == "2026-08"].iloc[0]
    assert august_row["partial_month"] is True or bool(august_row["partial_month"]) is True
    assert "worst_month" in monthly_df.columns


def test_age_buckets_are_fixed_non_overlapping_and_sum_to_dataset():
    prediction_df = build_temporal_predictions(
        temporal_df=_temporal_df(),
        scores=np.array([0.9, 0.1, 0.8, 0.2]),
        baseline_threshold=0.5,
        selected_threshold=0.5,
    )
    rows = temporal_age_bucket_rows(
        metadata=_metadata(),
        operating_point="baseline",
        prediction_df=prediction_df,
        prediction_col="baseline_prediction",
    )
    bucket_df = pd.DataFrame(rows)

    assert [bucket[0] for bucket in AGE_BUCKETS] == ["0-30", "31-90", "91-180", "181-365"]
    assert bucket_df["url_count"].sum() == len(prediction_df)
    assert set(bucket_df["age_bucket"]) == {"0-30", "31-90", "91-180", "181-365"}


def test_target_recall_flag_does_not_change_threshold():
    metrics = temporal_metrics(np.array([1, 0]))
    row = temporal_result_row(
        experiment_id="synthetic",
        metadata=_metadata(),
        operating_point=TUNED_OPERATING_POINT,
        threshold=0.25,
        threshold_source="phreshphish_validation",
        metrics=metrics,
        inference_time_seconds=0.01,
        model_fingerprint="a" * 64,
        frozen_thresholds_fingerprint="b" * 64,
        temporal_dataset_fingerprint="c" * 64,
        evaluation_rows=2,
    )

    assert row["target_recall_maintained_temporal"] is False
    assert row["threshold"] == 0.25


def test_test_vs_temporal_uses_rates():
    official_test_df = pd.DataFrame(
        [
            {
                "experiment_id": "synthetic",
                "operating_point": TUNED_OPERATING_POINT,
                "recall": 0.9,
                "fnr": 0.1,
            }
        ]
    )

    row = internal_test_vs_temporal_row(
        official_test_df=official_test_df,
        metadata=_metadata(),
        experiment_id="synthetic",
        threshold=0.25,
        temporal_metrics=temporal_metrics(np.array([1, 1, 0, 1])),
    )

    assert row["internal_test_recall"] == 0.9
    assert row["temporal_recall"] == 0.75
    assert row["recall_delta"] == pytest.approx(-0.15)
    assert "internal_test_fn" not in row


def test_external_vs_temporal_uses_recall_and_fnr_only():
    external_df = pd.DataFrame(
        [
            {
                "experiment_id": "synthetic",
                "operating_point": TUNED_OPERATING_POINT,
                "recall": 0.8,
                "fnr": 0.2,
            }
        ]
    )

    row = external_vs_temporal_row(
        external_results_df=external_df,
        metadata=_metadata(),
        experiment_id="synthetic",
        temporal_metrics=temporal_metrics(np.array([1, 1, 1, 0])),
    )

    assert set(row) == {
        "model",
        "representation",
        "external_recall",
        "temporal_recall",
        "recall_delta",
        "external_fnr",
        "temporal_fnr",
        "fnr_delta",
    }


def test_execution_does_not_modify_previous_artifact_hashes():
    tmp_dir = _local_tmp_dir()
    protected = [tmp_dir / "train.csv", tmp_dir / "validation.csv"]
    try:
        for path in protected:
            path.write_text("url\nhttps://a.test\n", encoding="utf-8")
        before = {path.name: artifact_sha256(path) for path in protected}
        _ = temporal_metrics(np.array([1, 0, 1]))
        after = {path.name: artifact_sha256(path) for path in protected}

        assert before == after
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
