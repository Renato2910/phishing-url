from pathlib import Path
import shutil
import sys
import uuid

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prepare_temporal_snapshot import (
    age_days_at_snapshot,
    build_manifest,
    build_temporal_final,
    download_phishtank_snapshot,
    normalize_phishtank_raw,
    parse_timestamp_series,
    validate_labels,
)
from src.results_registry import artifact_sha256


def _local_tmp_dir() -> Path:
    path = PROJECT_ROOT / "tests" / "_tmp" / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    return path


def _raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "phish_id": [1, 2, 3, 4],
            "url": [
                " https://phish-a.test/login ",
                "https://phish-a.test/login",
                "https://overlap.test/",
                "https://offline.test/",
            ],
            "submission_time": [
                "2026-08-24T20:00:00+00:00",
                "2026-08-24T20:01:00+00:00",
                "2026-08-24T20:02:00+00:00",
                "2026-08-24T20:03:00+00:00",
            ],
            "verified": ["yes", "yes", "yes", "yes"],
            "verification_time": [
                "2026-08-24T20:10:00+00:00",
                "2026-08-24T20:11:00+00:00",
                "2026-08-24T20:12:00+00:00",
                "2026-08-24T20:13:00+00:00",
            ],
            "online": ["yes", "yes", "yes", "no"],
        }
    )


def test_parse_timestamp_series_handles_valid_and_invalid_dates():
    parsed = parse_timestamp_series(
        pd.Series(["2026-08-24T20:00:00+00:00", "not-a-date"])
    )

    assert parsed.notna().tolist() == [True, False]


def test_normalization_keeps_only_verified_online_phishing_rows():
    snapshot = normalize_phishtank_raw(_raw_df(), "2026-08-24T21:00:00+00:00")

    assert len(snapshot) == 3
    assert set(snapshot["label"]) == {1}
    assert set(snapshot["source"]) == {"PhishTank"}
    assert "https://offline.test/" not in snapshot["url"].tolist()


def test_deduplication_and_overlap_filtering(monkeypatch):
    snapshot = normalize_phishtank_raw(_raw_df(), "2026-08-24T21:00:00+00:00")

    def fake_read_url_set(path):
        if path.name == "train.csv":
            return {"https://overlap.test/"}
        return set()

    monkeypatch.setattr("src.prepare_temporal_snapshot.read_url_set", fake_read_url_set)

    final_df, audit = build_temporal_final(snapshot)

    assert audit["total_rows"] == 3
    assert audit["unique_urls"] == 2
    assert audit["duplicates_removed"] == 1
    assert audit["overlap_train"] == 1
    assert audit["rows_removed_due_to_overlap"] == 1
    assert final_df["url"].tolist() == ["https://phish-a.test/login"]


def test_labels_must_be_only_one():
    with pytest.raises(ValueError):
        validate_labels(pd.DataFrame({"label": [1, 0]}))


def test_fingerprint_is_deterministic_for_same_file_content():
    tmp_dir = _local_tmp_dir()
    path = tmp_dir / "sample.csv"

    try:
        path.write_text("url,label\nhttps://a.test,1\n", encoding="utf-8")
        first = artifact_sha256(path)
        second = artifact_sha256(path)

        assert first == second
        assert len(first) == 64
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_manifest_contains_required_fields_and_recency_warning(monkeypatch):
    tmp_dir = _local_tmp_dir()
    raw_path = tmp_dir / "raw.csv"
    snapshot_path = tmp_dir / "snapshot.csv"
    final_path = tmp_dir / "final.csv"
    raw_df = _raw_df()
    snapshot_df = normalize_phishtank_raw(raw_df, "2026-08-24T21:00:00+00:00")

    def fake_read_url_set(_path):
        return set()

    try:
        monkeypatch.setattr("src.prepare_temporal_snapshot.PHISHTANK_TEMPORAL_SNAPSHOT_PATH", snapshot_path)
        monkeypatch.setattr("src.prepare_temporal_snapshot.PHISHTANK_TEMPORAL_FINAL_PATH", final_path)
        monkeypatch.setattr("src.prepare_temporal_snapshot.read_url_set", fake_read_url_set)

        final_df, audit = build_temporal_final(snapshot_df)
        raw_df.to_csv(raw_path, index=False)
        snapshot_df.to_csv(snapshot_path, index=False)
        final_df.to_csv(final_path, index=False)
        manifest = build_manifest(
            raw_path=raw_path,
            raw_df=raw_df,
            snapshot_df=snapshot_df,
            final_df=final_df,
            audit=audit,
            snapshot_timestamp="2026-10-24T21:00:00+00:00",
        )

        assert manifest["source"] == "PhishTank"
        assert manifest["raw_sha256"] == artifact_sha256(raw_path)
        assert manifest["processed_sha256"] == artifact_sha256(final_path)
        assert manifest["temporal_recency_warning"] is True
        assert manifest["validation_passed"] is True
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_age_days_at_snapshot_is_numeric():
    age = age_days_at_snapshot(
        "2026-08-23T21:00:00+00:00",
        "2026-08-24T21:00:00+00:00",
    )

    assert age == 1.0


def test_download_preserves_existing_raw_file(monkeypatch):
    tmp_dir = _local_tmp_dir()
    legacy_path = tmp_dir / "phishtank.csv"
    legacy_path.write_text("legacy", encoding="utf-8")

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b"url,label\nhttps://a.test,1\n"

    try:
        monkeypatch.setattr("src.prepare_temporal_snapshot.urlopen", lambda *_args, **_kwargs: FakeResponse())
        raw_path = download_phishtank_snapshot(
            source_url="https://example.test/feed.csv",
            snapshot_timestamp="2026-08-24T21:00:00+00:00",
            output_dir=tmp_dir / "snapshots",
        )

        assert raw_path.exists()
        assert raw_path.name.startswith("phishtank_20260824T210000Z")
        assert legacy_path.read_text(encoding="utf-8") == "legacy"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_build_temporal_final_does_not_modify_old_split_files(monkeypatch):
    tmp_dir = _local_tmp_dir()
    train_path = tmp_dir / "train.csv"
    validation_path = tmp_dir / "validation.csv"
    test_path = tmp_dir / "test.csv"
    for path in [train_path, validation_path, test_path]:
        path.write_text("url\nhttps://unchanged.test\n", encoding="utf-8")
    before = {path.name: artifact_sha256(path) for path in [train_path, validation_path, test_path]}

    def fake_read_url_set(_path):
        return set()

    try:
        monkeypatch.setattr("src.prepare_temporal_snapshot.read_url_set", fake_read_url_set)
        build_temporal_final(
            normalize_phishtank_raw(_raw_df(), "2026-08-24T21:00:00+00:00")
        )
        after = {path.name: artifact_sha256(path) for path in [train_path, validation_path, test_path]}

        assert before == after
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
