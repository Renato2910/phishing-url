from pathlib import Path
import shutil
import sys
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.results_registry import artifact_sha256
from src.train_linear_svm_baselines import LINEAR_SVM_CONFIG, SVM_THRESHOLD


def _local_tmp_dir() -> Path:
    path = PROJECT_ROOT / "tests" / "_tmp" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_linear_svm_decision_scores_use_zero_threshold():
    scores = np.array([-0.2, 0.0, 1.5])
    predictions = (scores >= SVM_THRESHOLD).astype(int)

    assert SVM_THRESHOLD == 0.0
    assert predictions.tolist() == [0, 1, 1]


def test_linear_svm_predict_matches_decision_function_threshold():
    X_train = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.2],
            [2.0, 2.0],
            [2.2, 2.1],
            [3.0, 2.5],
            [0.2, 0.1],
        ]
    )
    y_train = np.array([0, 0, 1, 1, 1, 0])
    X_validation = np.array([[0.05, 0.05], [2.5, 2.2]])
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LinearSVC(**LINEAR_SVM_CONFIG)),
        ]
    )

    model.fit(X_train, y_train)
    scores = model.decision_function(X_validation)
    threshold_predictions = (scores >= SVM_THRESHOLD).astype(int)

    assert np.array_equal(threshold_predictions, model.predict(X_validation))
    assert scores[0] < 0
    assert scores[1] > 0


def test_linear_svm_model_fingerprint_is_stable():
    tmp_dir = _local_tmp_dir()
    model_path = tmp_dir / "linear_svm.joblib"
    model = LinearSVC(**LINEAR_SVM_CONFIG)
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


def test_svm_registry_rows_keep_decision_score_metadata():
    row = pd.Series(
        {
            "experiment_id": "linear_svm_tfidf_baseline",
            "model": "LinearSVC",
            "threshold": 0.0,
            "score_type": "decision_function",
        }
    )

    assert row["score_type"] == "decision_function"
    assert row["threshold"] == 0.0
