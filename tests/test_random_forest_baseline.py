from pathlib import Path
import shutil
import sys
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import metrics_row
from src.results_registry import artifact_sha256, save_predictions, update_model_results
from src.train_random_forest_baseline import (
    EXPERIMENT_ID,
    RANDOM_FOREST_CONFIG,
    compare_threshold_predictions_with_model_predict,
    feature_importance_table,
    phishing_probability_index,
)


def _local_tmp_dir() -> Path:
    path = PROJECT_ROOT / "tests" / "_tmp" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sample_row(experiment_id: str, model: str, representation: str) -> dict:
    score_type = "decision_function" if model == "LinearSVC" else "probability"
    threshold = 0.0 if model == "LinearSVC" else 0.5
    return metrics_row(
        experiment_id=experiment_id,
        model=model,
        representation=representation,
        train_split="train",
        evaluation_split="validation",
        threshold=threshold,
        score_type=score_type,
        random_state=42,
        train_rows=4,
        evaluation_rows=2,
        feature_count=2,
        metrics={
            "recall": 0.5,
            "fnr": 0.5,
            "precision": 0.5,
            "f1": 0.5,
            "accuracy": 0.5,
            "average_precision": 0.5,
            "pr_auc": 0.5,
        },
        confusion={"tn": 1, "fp": 0, "fn": 1, "tp": 0},
        train_time_seconds=0.1,
        inference_time_seconds=0.01,
        model_path="model.joblib",
        model_fingerprint="abc",
        created_at="2026-08-11T00:00:00+00:00",
    )


def test_random_forest_configuration_is_fixed():
    assert RANDOM_FOREST_CONFIG["n_estimators"] == 300
    assert RANDOM_FOREST_CONFIG["criterion"] == "gini"
    assert RANDOM_FOREST_CONFIG["max_features"] == "sqrt"
    assert RANDOM_FOREST_CONFIG["class_weight"] is None
    assert RANDOM_FOREST_CONFIG["random_state"] == 42


def test_phishing_probability_index_uses_class_one_explicitly():
    classes = np.array([0, 1])

    assert phishing_probability_index(classes) == 1


def test_prediction_threshold_matches_random_forest_predict():
    X_train = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.2],
            [2.0, 2.0],
            [2.2, 2.1],
            [3.0, 2.8],
            [0.2, 0.1],
        ]
    )
    y_train = np.array([0, 0, 1, 1, 1, 0])
    X_validation = np.array([[0.0, 0.1], [2.5, 2.4]])
    model = RandomForestClassifier(n_estimators=11, random_state=42)

    model.fit(X_train, y_train)
    phishing_index = phishing_probability_index(model.classes_)
    scores = model.predict_proba(X_validation)[:, phishing_index]
    predictions = (scores >= 0.5).astype(int)

    assert np.array_equal(predictions, model.predict(X_validation))
    assert scores[0] < 0.5
    assert scores[1] > 0.5


def test_prediction_alignment_reports_exact_threshold_ties():
    alignment = compare_threshold_predictions_with_model_predict(
        scores=np.array([0.2, 0.5, 0.8]),
        threshold_predictions=np.array([0, 1, 1]),
        model_predictions=np.array([0, 0, 1]),
        threshold=0.5,
    )

    assert alignment["matches"] is False
    assert alignment["divergence_count"] == 1
    assert alignment["exact_threshold_tie_count"] == 1
    assert alignment["tie_divergence_count"] == 1
    assert alignment["non_tie_divergence_count"] == 0
    assert alignment["all_divergences_are_exact_threshold_ties"] is True


def test_feature_importance_table_validates_sum_and_ranking():
    feature_df = feature_importance_table(
        feature_names=["a", "b", "c"],
        importances=np.array([0.2, 0.5, 0.3]),
    )

    assert len(feature_df) == 3
    assert (feature_df["importance"] >= 0).all()
    assert np.isclose(feature_df["importance"].sum(), 1.0)
    assert feature_df["feature"].tolist() == ["b", "c", "a"]
    assert feature_df["rank"].tolist() == [1, 2, 3]


def test_registry_adds_random_forest_without_removing_prior_experiments(monkeypatch):
    tmp_dir = _local_tmp_dir()
    results_path = tmp_dir / "model_results.csv"
    monkeypatch.setattr("src.results_registry.MODEL_RESULTS_PATH", results_path)
    prior_rows = [
        _sample_row("logreg_lexical_baseline", "LogisticRegression", "lexical"),
        _sample_row("logreg_tfidf_baseline", "LogisticRegression", "tfidf"),
        _sample_row("linear_svm_lexical_baseline", "LinearSVC", "lexical"),
        _sample_row("linear_svm_tfidf_baseline", "LinearSVC", "tfidf"),
    ]
    pd.DataFrame(prior_rows).to_csv(results_path, index=False)

    try:
        update_model_results(
            _sample_row(EXPERIMENT_ID, "RandomForestClassifier", "lexical")
        )

        df = pd.read_csv(results_path)
        assert df["experiment_id"].tolist() == [
            "logreg_lexical_baseline",
            "logreg_tfidf_baseline",
            "linear_svm_lexical_baseline",
            "linear_svm_tfidf_baseline",
            EXPERIMENT_ID,
        ]
        assert df.loc[df["experiment_id"] == EXPERIMENT_ID, "score_type"].iloc[0] == (
            "probability"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_random_forest_predictions_preserve_validation_alignment():
    tmp_dir = _local_tmp_dir()
    validation_df = pd.DataFrame(
        {
            "url": ["https://a.test", "https://b.test"],
            "label": [0, 1],
        }
    )
    output_path = tmp_dir / "rf_predictions.csv"

    try:
        save_predictions(
            output_path=output_path,
            validation_df=validation_df,
            scores=np.array([0.1, 0.9]),
            predictions=np.array([0, 1]),
        )

        df = pd.read_csv(output_path)
        assert df["row_id"].tolist() == [0, 1]
        assert df["url"].tolist() == validation_df["url"].tolist()
        assert df["label"].tolist() == validation_df["label"].tolist()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_random_forest_model_fingerprint_is_sha256():
    tmp_dir = _local_tmp_dir()
    model_path = tmp_dir / "random_forest.joblib"
    model = RandomForestClassifier(n_estimators=3, random_state=42)
    X_train = np.array([[0, 0], [1, 1], [2, 2], [3, 3]])
    y_train = np.array([0, 0, 1, 1])

    try:
        model.fit(X_train, y_train)
        joblib.dump(model, model_path)

        fingerprint = artifact_sha256(model_path)
        assert len(fingerprint) == 64
        assert fingerprint == artifact_sha256(model_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
