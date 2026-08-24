from pathlib import Path
import json
import shutil
import sys
import uuid

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prepare_temporal_recent_dataset import (
    TEMPORAL_WINDOW_DAYS,
    build_recent_manifest,
    build_recent_temporal_dataset,
    monthly_distribution,
    prepare_temporal_recent_dataset,
)
from src.results_registry import artifact_sha256


SNAPSHOT_TIMESTAMP = "2026-08-24T21:57:24+00:00"
WINDOW_START = "2025-08-24T21:57:24+00:00"


def _local_tmp_dir() -> Path:
    path = PROJECT_ROOT / "tests" / "_tmp" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    return path


def _snapshot_manifest(fingerprint: str = "f" * 64) -> dict:
    return {
        "snapshot_timestamp": SNAPSHOT_TIMESTAMP,
        "processed_sha256": fingerprint,
    }


def _source_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "url": [
                "https://lower-bound.test",
                "https://upper-bound.test",
                "https://too-old.test",
                "https://legit-overlap.test",
                "https://train-overlap.test",
            ],
            "label": [1, 1, 1, 1, 1],
            "source": ["PhishTank"] * 5,
            "submission_time": [
                "2025-08-24T20:00:00+00:00",
                "2026-08-24T21:00:00+00:00",
                "2025-08-23T20:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
                "2026-01-02T00:00:00+00:00",
            ],
            "verification_time": [
                WINDOW_START,
                SNAPSHOT_TIMESTAMP,
                "2025-08-24T21:57:23+00:00",
                "2026-01-01T00:00:00+00:00",
                "2026-01-02T00:00:00+00:00",
            ],
            "snapshot_timestamp": [SNAPSHOT_TIMESTAMP] * 5,
        }
    )


def test_filter_uses_verification_time_and_365_day_window(monkeypatch):
    monkeypatch.setattr(
        "src.prepare_temporal_recent_dataset.read_url_set",
        lambda _path: set(),
    )

    recent_df, audit = build_recent_temporal_dataset(_source_df().iloc[:3], _snapshot_manifest())

    assert recent_df["url"].tolist() == [
        "https://lower-bound.test",
        "https://upper-bound.test",
    ]
    assert audit["recent_rows_before_legitphish_filter"] == 2
    assert recent_df["temporal_age_days"].between(0, TEMPORAL_WINDOW_DAYS).all()


def test_lower_and_upper_bounds_are_inclusive(monkeypatch):
    monkeypatch.setattr(
        "src.prepare_temporal_recent_dataset.read_url_set",
        lambda _path: set(),
    )

    recent_df, _audit = build_recent_temporal_dataset(_source_df().iloc[:2], _snapshot_manifest())

    assert set(recent_df["url"]) == {
        "https://lower-bound.test",
        "https://upper-bound.test",
    }
    assert sorted(recent_df["temporal_age_days"].round(8).tolist()) == [0.0, 365.0]


def test_future_verification_time_is_rejected(monkeypatch):
    monkeypatch.setattr(
        "src.prepare_temporal_recent_dataset.read_url_set",
        lambda _path: set(),
    )
    future_df = _source_df().iloc[:1].copy()
    future_df["verification_time"] = "2026-08-24T21:57:25+00:00"

    with pytest.raises(ValueError):
        build_recent_temporal_dataset(future_df, _snapshot_manifest())


def test_labels_must_be_only_one(monkeypatch):
    monkeypatch.setattr(
        "src.prepare_temporal_recent_dataset.read_url_set",
        lambda _path: set(),
    )
    invalid_df = _source_df().iloc[:1].copy()
    invalid_df["label"] = 0

    with pytest.raises(ValueError):
        build_recent_temporal_dataset(invalid_df, _snapshot_manifest())


def test_zero_overlap_with_phreshphish_is_required(monkeypatch):
    def fake_read_url_set(path):
        if path.name == "train.csv":
            return {"https://train-overlap.test"}
        return set()

    monkeypatch.setattr("src.prepare_temporal_recent_dataset.read_url_set", fake_read_url_set)

    with pytest.raises(ValueError):
        build_recent_temporal_dataset(_source_df(), _snapshot_manifest())


def test_legitphish_overlap_is_removed(monkeypatch):
    def fake_read_url_set(path):
        if path.name == "external_legitphish.csv":
            return {"https://legit-overlap.test"}
        return set()

    monkeypatch.setattr("src.prepare_temporal_recent_dataset.read_url_set", fake_read_url_set)

    recent_df, audit = build_recent_temporal_dataset(_source_df().iloc[:4], _snapshot_manifest())

    assert "https://legit-overlap.test" not in recent_df["url"].tolist()
    assert audit["overlap_legitphish_before_filter"] == 1
    assert audit["rows_removed_legitphish"] == 1
    assert audit["overlap_legitphish_after_filter"] == 0


def test_duplicates_are_removed_after_filter(monkeypatch):
    monkeypatch.setattr(
        "src.prepare_temporal_recent_dataset.read_url_set",
        lambda _path: set(),
    )
    duplicate_df = pd.concat([_source_df().iloc[:1], _source_df().iloc[:1]], ignore_index=True)

    recent_df, audit = build_recent_temporal_dataset(duplicate_df, _snapshot_manifest())

    assert len(recent_df) == 1
    assert audit["duplicate_rows"] == 1
    assert recent_df["url"].duplicated().sum() == 0


def test_temporal_age_days_is_calculated_from_verification_time(monkeypatch):
    monkeypatch.setattr(
        "src.prepare_temporal_recent_dataset.read_url_set",
        lambda _path: set(),
    )

    recent_df, _audit = build_recent_temporal_dataset(_source_df().iloc[:1], _snapshot_manifest())

    assert recent_df["temporal_age_days"].iloc[0] == 365.0


def test_monthly_distribution_is_deterministic(monkeypatch):
    monkeypatch.setattr(
        "src.prepare_temporal_recent_dataset.read_url_set",
        lambda _path: set(),
    )
    recent_df, _audit = build_recent_temporal_dataset(_source_df().iloc[:2], _snapshot_manifest())

    first = monthly_distribution(recent_df)
    second = monthly_distribution(recent_df)

    assert first.equals(second)
    assert first["year_month"].tolist() == ["2025-08", "2026-08"]


def test_manifest_contains_required_fields(monkeypatch):
    tmp_dir = _local_tmp_dir()
    recent_path = tmp_dir / "recent.csv"
    monthly_path = tmp_dir / "monthly.csv"

    try:
        monkeypatch.setattr(
            "src.prepare_temporal_recent_dataset.read_url_set",
            lambda _path: set(),
        )
        monkeypatch.setattr(
            "src.prepare_temporal_recent_dataset.PHISHTANK_TEMPORAL_RECENT_365D_PATH",
            recent_path,
        )
        monkeypatch.setattr(
            "src.prepare_temporal_recent_dataset.TEMPORAL_RECENT_365D_MONTHLY_DISTRIBUTION_PATH",
            monthly_path,
        )
        monkeypatch.setattr(
            "src.prepare_temporal_recent_dataset.PHISHTANK_TEMPORAL_FINAL_PATH",
            recent_path,
        )
        recent_df, audit = build_recent_temporal_dataset(_source_df().iloc[:2], _snapshot_manifest())
        monthly_df = monthly_distribution(recent_df)
        recent_path.write_text(recent_df.to_csv(index=False, lineterminator="\n"), encoding="utf-8")
        monthly_path.write_text(monthly_df.to_csv(index=False, lineterminator="\n"), encoding="utf-8")

        manifest = build_recent_manifest(
            source_df=_source_df().iloc[:2],
            recent_df=recent_df,
            monthly_distribution_df=monthly_df,
            audit=audit,
            snapshot_manifest=_snapshot_manifest(artifact_sha256(recent_path)),
            protected_before={"train": "a"},
            protected_after={"train": "a"},
        )

        assert manifest["temporal_reference_field"] == "verification_time"
        assert manifest["temporal_window_days"] == 365
        assert manifest["processed_sha256"] == artifact_sha256(recent_path)
        assert manifest["validation_passed"] is True
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_prepare_is_deterministic_and_preserves_previous_artifacts(monkeypatch):
    tmp_dir = _local_tmp_dir()
    source_path = tmp_dir / "phishtank_temporal_final.csv"
    manifest_path = tmp_dir / "temporal_snapshot_manifest.json"
    recent_path = tmp_dir / "phishtank_temporal_recent_365d.csv"
    recent_manifest_path = tmp_dir / "temporal_recent_365d_manifest.json"
    monthly_path = tmp_dir / "monthly.csv"
    protected_paths = {
        "src.prepare_temporal_recent_dataset.TRAIN_DATA_PATH": tmp_dir / "train.csv",
        "src.prepare_temporal_recent_dataset.VALIDATION_DATA_PATH": tmp_dir / "validation.csv",
        "src.prepare_temporal_recent_dataset.TEST_DATA_PATH": tmp_dir / "test.csv",
        "src.prepare_temporal_recent_dataset.EXTERNAL_DATA_PATH": tmp_dir / "external_legitphish.csv",
    }

    try:
        source_df = _source_df().iloc[:2]
        source_path.write_text(source_df.to_csv(index=False, lineterminator="\n"), encoding="utf-8")
        manifest_path.write_text(
            json.dumps(_snapshot_manifest(artifact_sha256(source_path))),
            encoding="utf-8",
        )
        for dotted_path, path in protected_paths.items():
            path.write_text("url\nhttps://unrelated.test\n", encoding="utf-8")
            monkeypatch.setattr(dotted_path, path)

        monkeypatch.setattr("src.prepare_temporal_recent_dataset.PHISHTANK_TEMPORAL_FINAL_PATH", source_path)
        monkeypatch.setattr("src.prepare_temporal_recent_dataset.TEMPORAL_SNAPSHOT_MANIFEST_PATH", manifest_path)
        monkeypatch.setattr("src.prepare_temporal_recent_dataset.PHISHTANK_TEMPORAL_RECENT_365D_PATH", recent_path)
        monkeypatch.setattr("src.prepare_temporal_recent_dataset.TEMPORAL_RECENT_365D_MANIFEST_PATH", recent_manifest_path)
        monkeypatch.setattr("src.prepare_temporal_recent_dataset.TEMPORAL_RECENT_365D_MONTHLY_DISTRIBUTION_PATH", monthly_path)
        before = {str(path): artifact_sha256(path) for path in protected_paths.values()}

        prepare_temporal_recent_dataset()
        first_fp = artifact_sha256(recent_path)
        prepare_temporal_recent_dataset()
        second_fp = artifact_sha256(recent_path)
        after = {str(path): artifact_sha256(path) for path in protected_paths.values()}

        assert first_fp == second_fp
        assert before == after
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
