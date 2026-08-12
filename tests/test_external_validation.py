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

from src.evaluate_external_legitphish import (
    EVALUATION_DATASET,
    _validate_external_inputs,
    _validate_external_prediction_alignment,
    _validate_frozen_metadata,
    _validate_frozen_threshold_fingerprint,
    _load_frozen_thresholds,
    _validate_model_fingerprint,
    external_result_row,
    generalization_summary_row,
    internal_test_vs_external_row,
    save_external_predictions,
)
from src.results_registry import artifact_sha256
from src.evaluate_official_test import (
    EXPERIMENT_CONFIGS,
    assert_ranking_metrics_equal,
    evaluate_scores_at_threshold,
    score_frozen_model,
)
from src.lexical_features import LEXICAL_FEATURE_NAMES


def _local_tmp_dir() -> Path:
    path = PROJECT_ROOT / "tests" / "_tmp" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    return path


def _external_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "url": ["https://legit.example", "https://phish.example"],
            "label": [0, 1],
            "source": ["legitphish", "legitphish"],
            "collected_at": ["2026-01-01", "2026-01-01"],
        }
    )


def _lexical_df() -> pd.DataFrame:
    df = _external_df().copy()
    for index, feature_name in enumerate(LEXICAL_FEATURE_NAMES):
        df[feature_name] = [float(index), float(index + 1)]
    return df


def _metadata(score_type: str = "probability") -> pd.Series:
    return pd.Series(
        {
            "model": "SyntheticModel",
            "representation": "lexical",
            "score_type": score_type,
            "model_fingerprint": "a" * 64,
        }
    )


def _metrics() -> dict:
    return evaluate_scores_at_threshold(
        y_true=np.array([0, 1]),
        scores=np.array([0.2, 0.8]),
        threshold=0.5,
    )


def test_external_score_frozen_model_does_not_call_fit():
    class FrozenModel:
        classes_ = np.array([1, 0])

        def fit(self, *_args, **_kwargs):
            raise AssertionError("fit nao deve ser chamado na validacao externa")

        def predict_proba(self, X):
            return np.column_stack([X[:, 0], 1 - X[:, 0]])

    scores, inference_time = score_frozen_model(
        model=FrozenModel(),
        X_test=np.array([[0.3], [0.9]]),
        score_method="predict_proba",
    )

    assert scores.tolist() == [0.3, 0.9]
    assert inference_time >= 0


def test_external_threshold_metadata_must_be_frozen():
    frozen = {
        "experiment_id": "logreg_lexical_baseline",
        "model_fingerprint": "a" * 64,
        "threshold_operator": ">=",
        "selection_split": "validation",
    }

    _validate_frozen_metadata(
        experiment_id="logreg_lexical_baseline",
        frozen=frozen,
        metadata=_metadata(),
    )

    frozen["selection_split"] = "test"
    with pytest.raises(ValueError):
        _validate_frozen_metadata(
            experiment_id="logreg_lexical_baseline",
            frozen=frozen,
            metadata=_metadata(),
        )


def test_external_thresholds_are_loaded_from_frozen_artifact():
    tmp_dir = _local_tmp_dir()
    threshold_path = tmp_dir / "frozen_thresholds.json"
    threshold_path.write_text(
        '{"logreg_lexical_baseline": {"selected_threshold": 0.226888}}',
        encoding="utf-8",
    )

    try:
        frozen = _load_frozen_thresholds(threshold_path)

        assert frozen["logreg_lexical_baseline"]["selected_threshold"] == 0.226888
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_external_frozen_threshold_fingerprint_must_match_official_test():
    official_test_df = pd.DataFrame(
        {
            "frozen_thresholds_fingerprint": ["f" * 64, "f" * 64],
        }
    )

    _validate_frozen_threshold_fingerprint(official_test_df, "f" * 64)

    with pytest.raises(ValueError):
        _validate_frozen_threshold_fingerprint(official_test_df, "0" * 64)


def test_external_model_fingerprint_is_validated_against_history():
    tmp_dir = _local_tmp_dir()
    model_path = tmp_dir / "model.joblib"
    model_path.write_bytes(b"frozen-model")
    metadata = pd.Series({"model_fingerprint": artifact_sha256(model_path)})

    try:
        fingerprint = _validate_model_fingerprint(
            experiment_id="synthetic_baseline",
            model_path=model_path,
            metadata=metadata,
        )
        assert fingerprint == metadata["model_fingerprint"]

        with pytest.raises(ValueError):
            _validate_model_fingerprint(
                experiment_id="synthetic_baseline",
                model_path=model_path,
                metadata=pd.Series({"model_fingerprint": "0" * 64}),
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_external_prediction_rule_and_alignment_are_line_by_line():
    tmp_dir = _local_tmp_dir()
    output_path = tmp_dir / "predictions.csv"

    try:
        save_external_predictions(
            output_path=output_path,
            external_df=_external_df(),
            scores=np.array([0.5, 0.49]),
            baseline_threshold=0.5,
            selected_threshold=0.4,
        )

        saved_df = pd.read_csv(output_path)
        assert saved_df["row_id"].tolist() == [0, 1]
        assert saved_df["url"].tolist() == _external_df()["url"].tolist()
        assert saved_df["baseline_prediction"].tolist() == [1, 0]
        assert saved_df["tuned_prediction"].tolist() == [1, 1]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_external_prediction_alignment_detects_url_mismatch():
    prediction_df = pd.DataFrame(
        {
            "row_id": [0, 1],
            "url": ["https://legit.example", "https://wrong.example"],
            "label": [0, 1],
        }
    )

    with pytest.raises(ValueError):
        _validate_external_prediction_alignment(prediction_df, _external_df())


def test_external_baseline_and_tuned_share_scores_and_ranking_metrics():
    y_true = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.4, 0.7])
    baseline_metrics = evaluate_scores_at_threshold(y_true, scores, threshold=0.5)
    tuned_metrics = evaluate_scores_at_threshold(y_true, scores, threshold=0.2)

    assert_ranking_metrics_equal(baseline_metrics, tuned_metrics)
    assert baseline_metrics["average_precision"] == tuned_metrics["average_precision"]
    assert baseline_metrics["pr_auc"] == tuned_metrics["pr_auc"]


def test_external_registry_has_twelve_rows_and_legitphish_dataset():
    rows = []
    for experiment_id in EXPERIMENT_CONFIGS:
        for operating_point in ["baseline", "recall95_tuned"]:
            rows.append(
                external_result_row(
                    experiment_id=experiment_id,
                    metadata=_metadata(),
                    operating_point=operating_point,
                    threshold=0.5,
                    threshold_source="validation_phreshphish",
                    target_recall=0.95,
                    metrics=_metrics(),
                    inference_time_seconds=0.01,
                    model_fingerprint="a" * 64,
                    frozen_thresholds_fingerprint="b" * 64,
                )
            )

    external_df = pd.DataFrame(rows)
    assert len(external_df) == 12
    assert set(external_df["evaluation_dataset"]) == {EVALUATION_DATASET}
    assert set(external_df["evaluation_split"]) == {"external"}


def test_external_target_recall_flag_is_observational():
    threshold_row = pd.Series(
        {
            "selected_threshold": 0.25,
            "selected_recall": 0.96,
            "selected_precision": 0.8,
        }
    )
    official_test_df = pd.DataFrame(
        [
            {
                "experiment_id": "logreg_lexical_baseline",
                "operating_point": "recall95_tuned",
                "recall": 0.97,
                "precision": 0.82,
                "pr_auc": 0.9,
            }
        ]
    )
    external_metrics = {"recall": 0.94, "precision": 0.7, "pr_auc": 0.85}

    row = generalization_summary_row(
        threshold_row=threshold_row,
        official_test_df=official_test_df,
        metadata=_metadata(),
        experiment_id="logreg_lexical_baseline",
        external_metrics=external_metrics,
    )

    assert row["target_recall_maintained_external"] is False
    assert row["external_recall"] == 0.94


def test_external_tfidf_input_must_remain_sparse_and_aligned(monkeypatch):
    monkeypatch.setattr("src.evaluate_external_legitphish.EXPECTED_EXTERNAL_ROWS", 2)
    _validate_external_inputs(
        external_df=_external_df(),
        external_lexical_df=_lexical_df(),
        X_external_tfidf=sparse.csr_matrix((2, 100000)),
    )

    with pytest.raises(ValueError):
        _validate_external_inputs(
            external_df=_external_df(),
            external_lexical_df=_lexical_df(),
            X_external_tfidf=np.zeros((2, 100000)),
        )


def test_external_lexical_feature_order_is_validated(monkeypatch):
    monkeypatch.setattr("src.evaluate_external_legitphish.EXPECTED_EXTERNAL_ROWS", 2)
    lexical_df = _lexical_df()
    moved_feature = LEXICAL_FEATURE_NAMES[0]
    reordered_columns = [
        column for column in lexical_df.columns if column != moved_feature
    ] + [moved_feature]
    lexical_df = lexical_df[reordered_columns]

    with pytest.raises(ValueError):
        _validate_external_inputs(
            external_df=_external_df(),
            external_lexical_df=lexical_df,
            X_external_tfidf=sparse.csr_matrix((2, 100000)),
        )


def test_internal_test_vs_external_comparison_uses_external_rates():
    official_test_df = pd.DataFrame(
        [
            {
                "experiment_id": "logreg_lexical_baseline",
                "operating_point": "recall95_tuned",
                "recall": 0.96,
                "fnr": 0.04,
                "precision": 0.8,
                "f1": 0.87,
                "pr_auc": 0.91,
            }
        ]
    )
    external_metrics = {
        "recall": 0.9,
        "fnr": 0.1,
        "precision": 0.7,
        "f1": 0.79,
        "pr_auc": 0.85,
    }

    row = internal_test_vs_external_row(
        official_test_df=official_test_df,
        external_metadata=_metadata(),
        experiment_id="logreg_lexical_baseline",
        threshold=0.25,
        external_metrics=external_metrics,
    )

    assert row["recall_delta"] == pytest.approx(-0.06)
    assert row["fnr_delta"] == pytest.approx(0.06)
    assert row["external_recall"] == 0.9
