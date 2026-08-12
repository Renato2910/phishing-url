from pathlib import Path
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

from src.evaluate_robustness import (
    _validate_frozen_metadata,
    build_robust_prediction_frame,
    generate_and_save_robust_tfidf,
    load_original_phishing_scores,
    model_summary_row,
    official_source_recall,
    robustness_metric_row,
    score_frozen_model,
    source_recall_from_prediction_frame,
    url_level_rows_for_model,
    validate_source_recall_matches_official,
    validate_vectorizer_for_robustness,
)
from src.evaluate_external_legitphish import _validate_model_fingerprint
from src.evaluate_official_test import THRESHOLD_OPERATOR
from src.results_registry import artifact_sha256


def _local_tmp_dir() -> Path:
    path = PROJECT_ROOT / "tests" / "_tmp" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    return path


def _robust_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "original_row_id": [10, 10, 11, 11],
            "perturbation_id": ["10:a", "10:b", "11:a", "11:b"],
            "perturbation_type": [
                "scheme_case",
                "hostname_case",
                "scheme_case",
                "hostname_case",
            ],
            "original_url": [
                "https://a.test",
                "https://a.test",
                "https://b.test",
                "https://b.test",
            ],
            "perturbed_url": [
                "HTTPS://a.test",
                "https://A.TeSt",
                "HTTPS://b.test",
                "https://B.TeSt",
            ],
            "label": [1, 1, 1, 1],
        }
    )


def _unbalanced_robust_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "original_row_id": [10, 10, 10, 11],
            "perturbation_id": ["10:a", "10:b", "10:c", "11:a"],
            "perturbation_type": [
                "scheme_case",
                "hostname_case",
                "empty_fragment",
                "scheme_case",
            ],
            "original_url": [
                "https://a.test",
                "https://a.test",
                "https://a.test",
                "https://b.test",
            ],
            "perturbed_url": [
                "HTTPS://a.test",
                "https://A.TeSt",
                "https://a.test#",
                "HTTPS://b.test",
            ],
            "label": [1, 1, 1, 1],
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


def _prediction_df() -> pd.DataFrame:
    return build_robust_prediction_frame(
        robust_df=_robust_df(),
        original_scores_by_row_id={10: 0.8, 11: 0.4},
        perturbed_scores=np.array([0.7, 0.3, 0.6, 0.2]),
        baseline_threshold=0.5,
        tuned_threshold=0.3,
    )


def test_no_fit_is_called_for_frozen_model_scoring():
    class FrozenModel:
        classes_ = np.array([0, 1])

        def fit(self, *_args, **_kwargs):
            raise AssertionError("fit nao deve ser chamado")

        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    scores, _elapsed = score_frozen_model(
        model=FrozenModel(),
        X_test=np.array([[0.1], [0.9]]),
        score_method="predict_proba",
    )

    assert scores.tolist() == [0.1, 0.9]


def test_tfidf_uses_transform_not_fit_transform(monkeypatch):
    tmp_dir = _local_tmp_dir()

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
        vocabulary_ = {"abc": 0}

        def fit(self, *_args, **_kwargs):
            raise AssertionError("fit nao deve ser chamado")

        def fit_transform(self, *_args, **_kwargs):
            raise AssertionError("fit_transform nao deve ser chamado")

        def transform(self, urls):
            return sparse.csr_matrix(np.ones((len(urls), 1), dtype=np.float32))

    try:
        monkeypatch.setattr(
            "src.evaluate_robustness.TFIDF_VECTORIZER_PATH",
            tmp_dir / "vectorizer.joblib",
        )
        monkeypatch.setattr(
            "src.evaluate_robustness.ROBUSTNESS_TFIDF_FEATURES_PATH",
            tmp_dir / "robust_tfidf.npz",
        )
        monkeypatch.setattr("src.evaluate_robustness.joblib.load", lambda _path: FrozenVectorizer())

        matrix, report = generate_and_save_robust_tfidf(_robust_df())

        assert sparse.issparse(matrix)
        assert matrix.shape == (4, 1)
        assert report["configuration_passed"] is True
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_vectorizer_configuration_is_validated():
    class Vectorizer:
        analyzer = "char"
        ngram_range = (3, 5)
        lowercase = False
        min_df = 2
        max_df = 1.0
        max_features = 100000
        sublinear_tf = True
        norm = "l2"
        dtype = np.float32
        vocabulary_ = {"abc": 0}

    report = validate_vectorizer_for_robustness(Vectorizer())
    assert report["configuration_passed"] is True

    Vectorizer.lowercase = True
    with pytest.raises(ValueError):
        validate_vectorizer_for_robustness(Vectorizer())


def test_model_fingerprint_is_validated():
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


def test_thresholds_must_come_from_frozen_metadata():
    frozen = {
        "experiment_id": "synthetic",
        "model_fingerprint": "a" * 64,
        "threshold_operator": ">=",
        "selection_split": "validation",
    }

    _validate_frozen_metadata("synthetic", frozen, _metadata())

    frozen["selection_split"] = "robustness"
    with pytest.raises(ValueError):
        _validate_frozen_metadata("synthetic", frozen, _metadata())


def test_prediction_rule_is_greater_equal_threshold():
    prediction_df = build_robust_prediction_frame(
        robust_df=_robust_df(),
        original_scores_by_row_id={10: 0.5, 11: 0.49},
        perturbed_scores=np.array([0.5, 0.49, 0.5, 0.1]),
        baseline_threshold=0.5,
        tuned_threshold=0.4,
    )

    assert THRESHOLD_OPERATOR == ">="
    assert prediction_df["original_baseline_prediction"].tolist() == [1, 1, 0, 0]
    assert prediction_df["perturbed_baseline_prediction"].tolist() == [1, 0, 1, 0]


def test_recall_retained_detection_and_flip_rates_are_computed():
    row = robustness_metric_row(
        experiment_id="synthetic",
        metadata=_metadata(),
        operating_point="baseline",
        threshold=0.5,
        perturbation_type="all",
        prediction_df=_prediction_df(),
        original_prediction_col="original_baseline_prediction",
        perturbed_prediction_col="perturbed_baseline_prediction",
    )

    assert row["applicable_source_recall"] == 0.5
    assert row["variant_weighted_original_recall"] == 0.5
    assert row["aggregate_perturbed_recall"] == 0.5
    assert row["retained_detection_rate"] == 0.5
    assert row["flip_to_fn_count"] == 1
    assert row["flip_to_fn_rate"] == 0.5
    assert row["recovery_count"] == 1


def test_worst_case_and_any_variant_evasion_are_computed():
    prediction_df = _prediction_df()
    url_rows = url_level_rows_for_model(
        metadata=_metadata(),
        operating_point="baseline",
        threshold=0.5,
        prediction_df=prediction_df,
    )
    summary = model_summary_row(
        metadata=_metadata(),
        operating_point="baseline",
        threshold=0.5,
        prediction_df=prediction_df,
        url_level_df=pd.DataFrame(url_rows),
    )

    assert summary["worst_case_url_robust_recall"] == 0.0
    assert summary["any_variant_evasion_count"] == 1
    assert summary["any_variant_evasion_denominator"] == 1
    assert summary["any_variant_evasion_rate"] == 1.0
    assert summary["worst_case_url_denominator"] == 2


def test_source_original_recall_is_not_weighted_by_variant_count():
    prediction_df = build_robust_prediction_frame(
        robust_df=_unbalanced_robust_df(),
        original_scores_by_row_id={10: 1.0, 11: 0.0},
        perturbed_scores=np.array([1.0, 1.0, 1.0, 0.0]),
        baseline_threshold=0.5,
        tuned_threshold=0.5,
    )

    source_recall = source_recall_from_prediction_frame(
        prediction_df,
        "original_baseline_prediction",
    )
    variant_weighted_recall = prediction_df["original_baseline_prediction"].mean()

    assert source_recall == 0.5
    assert variant_weighted_recall == 0.75


def test_variant_weighted_original_recall_can_differ_from_source_recall():
    prediction_df = build_robust_prediction_frame(
        robust_df=_unbalanced_robust_df(),
        original_scores_by_row_id={10: 1.0, 11: 0.0},
        perturbed_scores=np.array([1.0, 0.0, 1.0, 1.0]),
        baseline_threshold=0.5,
        tuned_threshold=0.5,
    )
    url_rows = url_level_rows_for_model(
        metadata=_metadata(),
        operating_point="baseline",
        threshold=0.5,
        prediction_df=prediction_df,
    )

    summary = model_summary_row(
        metadata=_metadata(),
        operating_point="baseline",
        threshold=0.5,
        prediction_df=prediction_df,
        url_level_df=pd.DataFrame(url_rows),
        official_recall=0.5,
    )

    assert summary["source_original_recall"] == 0.5
    assert summary["variant_weighted_original_recall"] == 0.75
    assert summary["variant_weighted_recall_delta"] == pytest.approx(-0.0)


def test_source_original_recall_matches_official_stage_9():
    official_test_df = pd.DataFrame(
        [
            {
                "experiment_id": "synthetic",
                "operating_point": "baseline",
                "recall": 0.5,
            }
        ]
    )

    official_recall = official_source_recall(
        official_test_df,
        experiment_id="synthetic",
        operating_point="baseline",
    )
    validate_source_recall_matches_official(
        experiment_id="synthetic",
        operating_point="baseline",
        source_recall=0.5,
        official_recall=official_recall,
    )

    with pytest.raises(ValueError):
        validate_source_recall_matches_official(
            experiment_id="synthetic",
            operating_point="baseline",
            source_recall=0.75,
            official_recall=official_recall,
        )


def test_original_prediction_alignment_uses_row_id(monkeypatch):
    tmp_dir = _local_tmp_dir()
    test_df = pd.DataFrame(
        {
            "url": ["https://legit.test", "https://phish.test"],
            "label": [0, 1],
        }
    )
    predictions = pd.DataFrame(
        {
            "row_id": [0, 1],
            "url": ["https://legit.test", "https://phish.test"],
            "label": [0, 1],
            "score": [0.1, 0.9],
            "prediction": [0, 1],
        }
    )
    prediction_dir = tmp_dir / "predictions"

    try:
        prediction_dir.mkdir()
        predictions.to_csv(prediction_dir / "logreg_lexical_test.csv", index=False)
        monkeypatch.setattr("src.evaluate_robustness.TEST_PREDICTIONS_DIR", prediction_dir)

        scores = load_original_phishing_scores("logreg_lexical_baseline", test_df)

        assert scores == {1: 0.9}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
