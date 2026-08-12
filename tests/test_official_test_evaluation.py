from pathlib import Path
import shutil
import sys
import uuid

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate_official_test import (
    THRESHOLD_OPERATOR,
    assert_ranking_metrics_equal,
    create_frozen_thresholds,
    evaluate_scores_at_threshold,
    official_result_row,
    save_test_predictions,
    score_frozen_model,
    validation_vs_test_row,
)
from src.results_registry import artifact_sha256


def _local_tmp_dir() -> Path:
    path = PROJECT_ROOT / "tests" / "_tmp" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_score_frozen_model_does_not_call_fit():
    class FrozenModel:
        classes_ = np.array([0, 1])

        def fit(self, *_args, **_kwargs):
            raise AssertionError("fit nao deve ser chamado na avaliacao oficial")

        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])

    scores, inference_time = score_frozen_model(
        model=FrozenModel(),
        X_test=np.array([[0.2], [0.8]]),
        score_method="predict_proba",
    )

    assert scores.tolist() == [0.2, 0.8]
    assert inference_time >= 0


def test_frozen_threshold_file_preserves_saved_threshold():
    tmp_dir = _local_tmp_dir()
    output_path = tmp_dir / "frozen_thresholds.json"
    model_path = tmp_dir / "model.joblib"
    model_path.write_bytes(b"model")
    fingerprint = artifact_sha256(model_path)
    threshold_selection_df = pd.DataFrame(
        [
            {
                "source_baseline_experiment": "logreg_lexical_baseline",
                "score_type": "probability",
                "baseline_threshold": 0.5,
                "selected_threshold": 0.25,
                "target_recall": 0.95,
            },
            *[
                {
                    "source_baseline_experiment": experiment,
                    "score_type": "probability",
                    "baseline_threshold": 0.5,
                    "selected_threshold": 0.2,
                    "target_recall": 0.95,
                }
                for experiment in [
                    "logreg_tfidf_baseline",
                    "linear_svm_lexical_baseline",
                    "linear_svm_tfidf_baseline",
                    "random_forest_lexical_baseline",
                    "xgboost_lexical_baseline",
                ]
            ],
        ]
    )
    model_results_df = pd.DataFrame(
        [
            {"experiment_id": experiment, "model_fingerprint": fingerprint}
            for experiment in threshold_selection_df["source_baseline_experiment"]
        ]
    )

    try:
        frozen = create_frozen_thresholds(
            threshold_selection_df=threshold_selection_df,
            model_results_df=model_results_df,
            output_path=output_path,
        )

        assert frozen["logreg_lexical_baseline"]["selected_threshold"] == 0.25
        assert output_path.exists()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_prediction_uses_score_greater_equal_threshold():
    metrics = evaluate_scores_at_threshold(
        y_true=np.array([1, 0]),
        scores=np.array([0.5, 0.4]),
        threshold=0.5,
    )

    assert THRESHOLD_OPERATOR == ">="
    assert metrics["tp"] == 1
    assert metrics["predicted_positive"] == 1


def test_baseline_and_tuned_share_scores_and_keep_ranking_metrics():
    y_true = np.array([0, 1, 0, 1])
    scores = np.array([0.2, 0.7, 0.4, 0.9])
    baseline_metrics = evaluate_scores_at_threshold(y_true, scores, threshold=0.5)
    tuned_metrics = evaluate_scores_at_threshold(y_true, scores, threshold=0.3)

    assert_ranking_metrics_equal(baseline_metrics, tuned_metrics)
    assert baseline_metrics["average_precision"] == tuned_metrics["average_precision"]
    assert baseline_metrics["pr_auc"] == tuned_metrics["pr_auc"]


def test_save_test_predictions_preserves_alignment():
    tmp_dir = _local_tmp_dir()
    output_path = tmp_dir / "test_predictions.csv"
    test_df = pd.DataFrame(
        {
            "url": ["https://a.test", "https://b.test"],
            "label": [0, 1],
        }
    )

    try:
        save_test_predictions(
            output_path=output_path,
            test_df=test_df,
            scores=np.array([0.2, 0.8]),
            baseline_threshold=0.5,
            selected_threshold=0.3,
        )

        saved_df = pd.read_csv(output_path)
        assert saved_df["row_id"].tolist() == [0, 1]
        assert saved_df["url"].tolist() == test_df["url"].tolist()
        assert saved_df["label"].tolist() == test_df["label"].tolist()
        assert saved_df["baseline_prediction"].tolist() == [0, 1]
        assert saved_df["tuned_prediction"].tolist() == [0, 1]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_official_registry_has_twelve_rows_for_six_models():
    rows = []
    metadata = pd.Series(
        {
            "model": "SyntheticModel",
            "representation": "lexical",
            "score_type": "probability",
        }
    )
    metrics = evaluate_scores_at_threshold(
        y_true=np.array([0, 1]),
        scores=np.array([0.2, 0.8]),
        threshold=0.5,
    )

    for index in range(6):
        experiment_id = f"model_{index}"
        for operating_point in ["baseline", "recall95_tuned"]:
            rows.append(
                official_result_row(
                    experiment_id=experiment_id,
                    metadata=metadata,
                    operating_point=operating_point,
                    threshold=0.5,
                    threshold_source="validation",
                    target_recall=0.95,
                    metrics=metrics,
                    inference_time_seconds=0.01,
                    model_fingerprint="a" * 64,
                    frozen_thresholds_fingerprint="b" * 64,
                )
            )

    official_df = pd.DataFrame(rows)
    assert len(official_df) == 12
    assert set(official_df["operating_point"]) == {"baseline", "recall95_tuned"}


def test_model_fingerprint_is_compared_from_file():
    tmp_dir = _local_tmp_dir()
    model_path = tmp_dir / "model.joblib"

    try:
        joblib.dump({"frozen": True}, model_path)
        fingerprint = artifact_sha256(model_path)

        assert len(fingerprint) == 64
        assert fingerprint == artifact_sha256(model_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_target_recall_maintained_on_test_is_observational():
    threshold_row = pd.Series(
        {
            "source_baseline_experiment": "synthetic",
            "selected_threshold": 0.3,
            "selected_recall": 0.96,
            "selected_precision": 0.8,
            "selected_fnr": 0.04,
            "selected_fn": 4,
            "selected_fp": 20,
        }
    )
    metadata = pd.Series({"model": "SyntheticModel", "representation": "lexical"})
    test_metrics = {
        "recall": 0.94,
        "precision": 0.82,
        "fnr": 0.06,
        "fn": 6,
        "fp": 18,
    }

    row = validation_vs_test_row(threshold_row, metadata, test_metrics)

    assert row["target_recall_maintained_on_test"] is False
    assert row["validation_threshold"] == 0.3
