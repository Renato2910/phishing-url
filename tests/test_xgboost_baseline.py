from pathlib import Path
import shutil
import sys
import uuid

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import metrics_row
from src.lexical_features import LEXICAL_FEATURE_NAMES
from src.results_registry import artifact_sha256, save_predictions, update_model_results
from src.train_xgboost_baseline import (
    EXPERIMENT_ID,
    THRESHOLD_OPERATOR,
    XGBOOST_CONFIG,
    booster_gain_table,
    compare_threshold_predictions_with_model_predict,
    feature_importance_table,
    phishing_probability_index,
    validate_probability_scores,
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
        threshold_operator=THRESHOLD_OPERATOR,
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


def _small_lexical_frame() -> tuple[pd.DataFrame, np.ndarray]:
    values = np.zeros((8, len(LEXICAL_FEATURE_NAMES)), dtype=float)
    values[:, 0] = [1, 2, 1, 2, 10, 11, 12, 13]
    values[:, 1] = [0, 1, 0, 1, 8, 9, 10, 11]
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    return pd.DataFrame(values, columns=LEXICAL_FEATURE_NAMES), y


def test_xgboost_configuration_is_fixed():
    assert XGBOOST_CONFIG["n_estimators"] == 300
    assert XGBOOST_CONFIG["learning_rate"] == 0.05
    assert XGBOOST_CONFIG["max_depth"] == 6
    assert XGBOOST_CONFIG["min_child_weight"] == 1
    assert XGBOOST_CONFIG["subsample"] == 0.8
    assert XGBOOST_CONFIG["colsample_bytree"] == 0.8
    assert XGBOOST_CONFIG["reg_alpha"] == 0.0
    assert XGBOOST_CONFIG["reg_lambda"] == 1.0
    assert XGBOOST_CONFIG["objective"] == "binary:logistic"
    assert XGBOOST_CONFIG["eval_metric"] == "logloss"
    assert XGBOOST_CONFIG["random_state"] == 42
    assert XGBOOST_CONFIG["n_jobs"] == -1
    assert XGBOOST_CONFIG["verbosity"] == 0


def test_phishing_probability_index_uses_class_one_explicitly():
    assert phishing_probability_index(np.array([0, 1])) == 1


def test_xgboost_scores_are_probabilities_and_thresholded_predictions():
    X_train, y_train = _small_lexical_frame()
    X_validation = X_train.iloc[[0, 7]].copy()
    model = XGBClassifier(
        n_estimators=5,
        learning_rate=0.1,
        max_depth=2,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )

    model.fit(X_train, y_train)
    phishing_index = phishing_probability_index(model.classes_)
    scores = model.predict_proba(X_validation)[:, phishing_index]
    validate_probability_scores(scores)
    predictions = (scores >= 0.5).astype(int)

    assert ((scores >= 0.0) & (scores <= 1.0)).all()
    assert predictions.tolist() == [0, 1]
    assert np.array_equal(predictions, model.predict(X_validation))


def test_threshold_tie_logic_allows_only_exact_tie_divergence():
    alignment = compare_threshold_predictions_with_model_predict(
        scores=np.array([0.1, 0.5, 0.9]),
        threshold_predictions=np.array([0, 1, 1]),
        model_predictions=np.array([0, 0, 1]),
        threshold=0.5,
    )

    assert alignment["exact_threshold_tie_count"] == 1
    assert alignment["tie_divergence_count"] == 1
    assert alignment["non_tie_divergence_count"] == 0


def test_uses_34_lexical_features_in_expected_order():
    X_train, _ = _small_lexical_frame()

    assert X_train.columns.tolist() == LEXICAL_FEATURE_NAMES
    assert X_train.shape[1] == 34


def test_xgboost_registry_adds_experiment_without_removing_history(monkeypatch):
    tmp_dir = _local_tmp_dir()
    results_path = tmp_dir / "model_results.csv"
    monkeypatch.setattr("src.results_registry.MODEL_RESULTS_PATH", results_path)
    prior_rows = [
        _sample_row("logreg_lexical_baseline", "LogisticRegression", "lexical"),
        _sample_row("logreg_tfidf_baseline", "LogisticRegression", "tfidf"),
        _sample_row("linear_svm_lexical_baseline", "LinearSVC", "lexical"),
        _sample_row("linear_svm_tfidf_baseline", "LinearSVC", "tfidf"),
        _sample_row("random_forest_lexical_baseline", "RandomForestClassifier", "lexical"),
    ]
    pd.DataFrame(prior_rows).to_csv(results_path, index=False)

    try:
        update_model_results(_sample_row(EXPERIMENT_ID, "XGBClassifier", "lexical"))

        df = pd.read_csv(results_path)
        assert df["experiment_id"].tolist() == [
            "logreg_lexical_baseline",
            "logreg_tfidf_baseline",
            "linear_svm_lexical_baseline",
            "linear_svm_tfidf_baseline",
            "random_forest_lexical_baseline",
            EXPERIMENT_ID,
        ]
        assert df.loc[df["experiment_id"] == EXPERIMENT_ID, "score_type"].iloc[0] == (
            "probability"
        )
        assert df.loc[
            df["experiment_id"] == EXPERIMENT_ID,
            "threshold_operator",
        ].iloc[0] == ">="
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_xgboost_predictions_preserve_validation_alignment():
    tmp_dir = _local_tmp_dir()
    validation_df = pd.DataFrame(
        {
            "url": ["https://a.test", "https://b.test"],
            "label": [0, 1],
        }
    )
    output_path = tmp_dir / "xgb_predictions.csv"

    try:
        save_predictions(
            output_path=output_path,
            validation_df=validation_df,
            scores=np.array([0.25, 0.75]),
            predictions=np.array([0, 1]),
        )

        df = pd.read_csv(output_path)
        assert df["row_id"].tolist() == [0, 1]
        assert df["url"].tolist() == validation_df["url"].tolist()
        assert df["label"].tolist() == validation_df["label"].tolist()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_xgboost_feature_importance_has_all_features_and_descending_rank():
    importance_df = feature_importance_table(
        feature_names=["a", "b", "c"],
        importances=np.array([0.0, 2.0, 1.0]),
        importance_type="feature_importances_gain",
    )

    assert len(importance_df) == 3
    assert (importance_df["importance"] >= 0).all()
    assert importance_df["feature"].tolist() == ["b", "c", "a"]
    assert importance_df["rank"].tolist() == [1, 2, 3]


def test_booster_gain_table_maps_missing_features_to_zero():
    class FakeBooster:
        def get_score(self, importance_type):
            assert importance_type == "gain"
            return {"f0": 2.0, "feature_b": 1.0}

    booster_df = booster_gain_table(["feature_a", "feature_b", "feature_c"], FakeBooster())

    assert len(booster_df) == 3
    assert booster_df.set_index("feature").loc["feature_c", "importance"] == 0.0
    assert booster_df.iloc[0]["importance"] == 2.0


def test_xgboost_model_fingerprint_is_sha256():
    tmp_dir = _local_tmp_dir()
    model_path = tmp_dir / "xgboost.joblib"
    X_train, y_train = _small_lexical_frame()
    model = XGBClassifier(
        n_estimators=3,
        max_depth=2,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )

    try:
        model.fit(X_train, y_train)
        joblib.dump(model, model_path)

        fingerprint = artifact_sha256(model_path)
        assert len(fingerprint) == 64
        assert fingerprint == artifact_sha256(model_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
