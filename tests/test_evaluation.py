from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (
    DEFAULT_THRESHOLD,
    compute_binary_classification_metrics,
    score_and_evaluate,
)


def test_recall_fnr_and_confusion_matrix():
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.8, 0.4, 0.9])
    predictions = np.array([0, 1, 0, 1])

    metrics, confusion, _ = compute_binary_classification_metrics(
        y_true=y_true,
        scores=scores,
        predictions=predictions,
    )

    assert metrics["recall"] == 0.5
    assert metrics["fnr"] == 0.5
    assert confusion == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}


def test_average_precision_and_pr_auc_are_computed():
    y_true = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8])
    predictions = np.array([0, 1, 0, 1])

    metrics, _, pr_curve = compute_binary_classification_metrics(
        y_true=y_true,
        scores=scores,
        predictions=predictions,
    )

    assert metrics["average_precision"] > 0
    assert metrics["pr_auc"] > 0
    assert len(pr_curve["precision"]) == len(pr_curve["recall"])


def test_score_and_evaluate_measures_inference_and_thresholds_scores():
    y_true = np.array([0, 1, 1])

    result = score_and_evaluate(
        y_true=y_true,
        score_function=lambda: np.array([0.2, 0.6, 0.4]),
        threshold=DEFAULT_THRESHOLD,
    )

    assert result.predictions.tolist() == [0, 1, 0]
    assert result.confusion_matrix["fn"] == 1
    assert result.inference_time_seconds >= 0


def test_score_and_evaluate_supports_linear_svm_decision_threshold():
    y_true = np.array([0, 0, 1, 1])

    result = score_and_evaluate(
        y_true=y_true,
        score_function=lambda: np.array([-1.5, 0.2, -0.1, 2.0]),
        threshold=0.0,
    )

    assert result.predictions.tolist() == [0, 1, 0, 1]
    assert result.confusion_matrix == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert result.metrics["average_precision"] > 0


def test_small_logistic_regression_training_produces_phishing_scores():
    X_train = np.array([[0, 0], [0, 1], [2, 2], [3, 2]])
    y_train = np.array([0, 0, 1, 1])
    X_validation = np.array([[0, 0], [3, 3]])
    model = LogisticRegression(solver="liblinear", random_state=42)

    model.fit(X_train, y_train)
    scores = model.predict_proba(X_validation)[:, 1]

    assert scores.shape == (2,)
    assert scores[1] > scores[0]
