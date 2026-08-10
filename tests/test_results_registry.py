from pathlib import Path
import json
import sys
import shutil
import uuid

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import metrics_row
from src.results_registry import (
    artifact_sha256,
    backfill_score_type_in_experiment_jsons,
    save_experiment_json,
    save_predictions,
    update_model_results,
)


def _local_tmp_dir() -> Path:
    path = PROJECT_ROOT / "tests" / "_tmp" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    return path


def _sample_row(experiment_id: str, recall: float):
    return metrics_row(
        experiment_id=experiment_id,
        model="LogisticRegression",
        representation="lexical",
        train_split="train",
        evaluation_split="validation",
        threshold=0.5,
        score_type="probability",
        random_state=42,
        train_rows=2,
        evaluation_rows=2,
        feature_count=2,
        metrics={
            "recall": recall,
            "fnr": 1 - recall,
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
        created_at="2026-08-10T00:00:00+00:00",
    )


def test_update_model_results_replaces_by_experiment_id(monkeypatch):
    tmp_dir = _local_tmp_dir()
    results_path = tmp_dir / "model_results.csv"
    monkeypatch.setattr("src.results_registry.MODEL_RESULTS_PATH", results_path)

    try:
        update_model_results(_sample_row("exp1", 0.1))
        update_model_results(_sample_row("exp1", 0.9))

        df = pd.read_csv(results_path)
        assert len(df) == 1
        assert df.loc[0, "experiment_id"] == "exp1"
        assert df.loc[0, "recall"] == 0.9
        assert df.loc[0, "score_type"] == "probability"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_update_model_results_backfills_score_type_for_old_logreg_rows(monkeypatch):
    tmp_dir = _local_tmp_dir()
    results_path = tmp_dir / "model_results.csv"
    monkeypatch.setattr("src.results_registry.MODEL_RESULTS_PATH", results_path)

    old_logreg_row = _sample_row("logreg_lexical_baseline", 0.8)
    old_logreg_row.pop("score_type")
    pd.DataFrame([old_logreg_row]).to_csv(results_path, index=False)

    try:
        update_model_results(
            {
                **_sample_row("linear_svm_lexical_baseline", 0.7),
                "model": "LinearSVC",
                "threshold": 0.0,
                "score_type": "decision_function",
            }
        )

        df = pd.read_csv(results_path)
        assert df["experiment_id"].tolist() == [
            "logreg_lexical_baseline",
            "linear_svm_lexical_baseline",
        ]
        assert df.loc[0, "score_type"] == "probability"
        assert df.loc[1, "score_type"] == "decision_function"
        assert df.loc[0, "recall"] == 0.8
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_backfill_score_type_in_experiment_jsons(monkeypatch):
    tmp_dir = _local_tmp_dir()
    monkeypatch.setattr("src.results_registry.EXPERIMENT_METRICS_DIR", tmp_dir)
    payload = {"experiment_id": "logreg_tfidf_baseline", "model": "LogisticRegression"}
    json_path = tmp_dir / "logreg_tfidf_baseline.json"
    json_path.write_text(
        '{"experiment_id":"logreg_tfidf_baseline","model":"LogisticRegression"}',
        encoding="utf-8",
    )

    try:
        backfill_score_type_in_experiment_jsons()

        saved = json.loads(json_path.read_text(encoding="utf-8"))
        assert saved["score_type"] == "probability"
        assert payload["experiment_id"] == saved["experiment_id"]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_save_experiment_json(monkeypatch):
    tmp_dir = _local_tmp_dir()
    monkeypatch.setattr("src.results_registry.EXPERIMENT_METRICS_DIR", tmp_dir)

    try:
        output_path = save_experiment_json("exp1", {"experiment_id": "exp1"})

        assert output_path.exists()
        assert "exp1" in output_path.read_text(encoding="utf-8")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_save_predictions_preserves_alignment(monkeypatch):
    tmp_dir = _local_tmp_dir()
    monkeypatch.setattr("src.results_registry.PREDICTIONS_REPORTS_DIR", tmp_dir)
    validation_df = pd.DataFrame(
        {
            "url": ["https://a.test", "https://b.test"],
            "label": [0, 1],
            "source": ["phreshphish_train", "phreshphish_train"],
            "collected_at": ["", ""],
        }
    )
    output_path = tmp_dir / "predictions.csv"

    try:
        save_predictions(
            output_path=output_path,
            validation_df=validation_df,
            scores=[0.2, 0.8],
            predictions=pd.Series([0, 1]),
        )

        df = pd.read_csv(output_path)
        assert df["row_id"].tolist() == [0, 1]
        assert df["url"].tolist() == validation_df["url"].tolist()
        assert df["label"].tolist() == validation_df["label"].tolist()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_save_predictions_keeps_negative_and_positive_decision_scores():
    tmp_dir = _local_tmp_dir()
    validation_df = pd.DataFrame(
        {
            "url": ["https://a.test", "https://b.test"],
            "label": [0, 1],
        }
    )
    output_path = tmp_dir / "svm_predictions.csv"

    try:
        save_predictions(
            output_path=output_path,
            validation_df=validation_df,
            scores=[-1.25, 0.75],
            predictions=pd.Series([0, 1]),
        )

        df = pd.read_csv(output_path)
        assert df["score"].tolist() == [-1.25, 0.75]
        assert df["prediction"].tolist() == [0, 1]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_save_predictions_detects_misalignment():
    tmp_dir = _local_tmp_dir()
    validation_df = pd.DataFrame(
        {
            "url": ["https://a.test", "https://b.test"],
            "label": [0, 1],
        }
    )

    try:
        with pytest.raises(ValueError):
            save_predictions(
                output_path=tmp_dir / "bad.csv",
                validation_df=validation_df,
                scores=[0.2],
                predictions=pd.Series([0]),
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_artifact_sha256():
    tmp_dir = _local_tmp_dir()
    artifact_path = tmp_dir / "model.joblib"

    try:
        artifact_path.write_bytes(b"model-bytes")
        fingerprint = artifact_sha256(artifact_path)

        assert len(fingerprint) == 64
        assert fingerprint == artifact_sha256(artifact_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
