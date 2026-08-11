from pathlib import Path
import json
import shutil
import sys
import uuid

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.select_recall_thresholds import _process_experiment
from src.threshold_selection import (
    THRESHOLD_OPERATOR,
    assert_ranking_metrics_invariant,
    generate_candidate_thresholds,
    metrics_at_threshold,
    select_threshold,
    threshold_curve_dataframe,
    validate_probability_scores,
)


def _local_tmp_dir() -> Path:
    path = PROJECT_ROOT / "tests" / "_tmp" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_selection_rule_chooses_max_precision_subject_to_target_recall():
    y_true = np.array([1, 1, 1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.65, 0.1])
    curve_df = threshold_curve_dataframe(y_true, scores)

    selected_row, achieved = select_threshold(curve_df, target_recall=0.75)

    assert achieved is True
    assert selected_row["threshold"] == 0.7
    assert selected_row["precision"] == 1.0


def test_tie_break_uses_f1_after_precision():
    curve_df = pd.DataFrame(
        [
            {"threshold": 0.8, "recall": 0.95, "precision": 0.8, "f1": 0.82},
            {"threshold": 0.7, "recall": 0.96, "precision": 0.8, "f1": 0.84},
        ]
    )

    selected_row, achieved = select_threshold(curve_df, target_recall=0.95)

    assert achieved is True
    assert selected_row["threshold"] == 0.7


def test_tie_break_uses_largest_threshold_after_precision_and_f1():
    curve_df = pd.DataFrame(
        [
            {"threshold": 0.3, "recall": 0.95, "precision": 0.8, "f1": 0.84},
            {"threshold": 0.5, "recall": 0.95, "precision": 0.8, "f1": 0.84},
        ]
    )

    selected_row, achieved = select_threshold(curve_df, target_recall=0.95)

    assert achieved is True
    assert selected_row["threshold"] == 0.5


def test_impossible_target_selects_best_available_recall():
    curve_df = pd.DataFrame(
        [
            {"threshold": 0.8, "recall": 0.6, "precision": 1.0, "f1": 0.75},
            {"threshold": 0.2, "recall": 0.8, "precision": 0.5, "f1": 0.62},
        ]
    )

    selected_row, achieved = select_threshold(curve_df, target_recall=1.1)

    assert achieved is False
    assert selected_row["recall"] == 0.8


def test_decision_scores_can_be_negative():
    y_true = np.array([0, 1, 1, 0])
    scores = np.array([-2.0, -0.5, 0.1, 1.4])

    thresholds = generate_candidate_thresholds(scores)
    curve_df = threshold_curve_dataframe(y_true, scores, thresholds)

    assert thresholds.tolist() == [1.4, 0.1, -0.5, -2.0]
    assert curve_df["threshold"].min() == -2.0


def test_probability_scores_are_validated():
    validate_probability_scores(np.array([0.0, 0.2, 1.0]))

    with pytest.raises(ValueError):
        validate_probability_scores(np.array([-0.1, 0.5]))


def test_threshold_operator_is_greater_equal():
    metrics = metrics_at_threshold(
        y_true=np.array([1]),
        scores=np.array([0.5]),
        threshold=0.5,
    )

    assert THRESHOLD_OPERATOR == ">="
    assert metrics["tp"] == 1
    assert metrics["recall"] == 1.0


def test_average_precision_and_pr_auc_are_invariant_across_thresholds():
    y_true = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.8, 0.4, 0.9])
    baseline_metrics = metrics_at_threshold(y_true, scores, threshold=0.5)
    selected_metrics = metrics_at_threshold(y_true, scores, threshold=0.2)

    assert_ranking_metrics_invariant(baseline_metrics, selected_metrics)
    assert baseline_metrics["average_precision"] == selected_metrics["average_precision"]
    assert baseline_metrics["pr_auc"] == selected_metrics["pr_auc"]


def test_threshold_persistence_preserves_prediction_alignment(monkeypatch):
    tmp_dir = _local_tmp_dir()
    monkeypatch.setattr("src.select_recall_thresholds.THRESHOLD_CURVES_DIR", tmp_dir / "curves")
    monkeypatch.setattr(
        "src.select_recall_thresholds.THRESHOLD_EXPERIMENTS_DIR",
        tmp_dir / "experiments",
    )
    monkeypatch.setattr(
        "src.select_recall_thresholds.THRESHOLD_TUNED_PREDICTIONS_DIR",
        tmp_dir / "predictions",
    )
    prediction_df = pd.DataFrame(
        {
            "row_id": [0, 1, 2, 3],
            "url": ["a", "b", "c", "d"],
            "label": [1, 1, 0, 0],
            "score": [0.9, 0.4, 0.6, 0.1],
            "prediction": [1, 0, 1, 0],
        }
    )
    metadata = pd.Series(
        {
            "model": "SyntheticModel",
            "representation": "lexical",
            "score_type": "probability",
            "threshold": 0.5,
        }
    )

    try:
        row = _process_experiment(
            source_experiment="synthetic_baseline",
            metadata=metadata,
            prediction_df=prediction_df,
        )

        tuned_path = tmp_dir / "predictions" / "synthetic_baseline_validation_recall95.csv"
        curve_path = tmp_dir / "curves" / "synthetic_baseline_threshold_curve.csv"
        json_path = tmp_dir / "experiments" / "synthetic_baseline_threshold.json"
        tuned_df = pd.read_csv(tuned_path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))

        assert curve_path.exists()
        assert row["source_baseline_experiment"] == "synthetic_baseline"
        assert tuned_df["row_id"].tolist() == prediction_df["row_id"].tolist()
        assert tuned_df["url"].tolist() == prediction_df["url"].tolist()
        assert tuned_df["label"].tolist() == prediction_df["label"].tolist()
        assert payload["validation_passed"] is True
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
