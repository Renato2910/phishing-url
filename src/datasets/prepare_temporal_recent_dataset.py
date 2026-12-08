from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    EXTERNAL_DATA_PATH,
    PHISHTANK_TEMPORAL_FINAL_PATH,
    PHISHTANK_TEMPORAL_RECENT_365D_PATH,
    TEMPORAL_RECENT_365D_MANIFEST_PATH,
    TEMPORAL_RECENT_365D_MONTHLY_DISTRIBUTION_PATH,
    TEMPORAL_SNAPSHOT_MANIFEST_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
)
from src.datasets.prepare_temporal_snapshot import parse_timestamp_series, read_url_set
from src.datasets.preprocessing import normalize_url
from src.training.results_registry import artifact_sha256


TEMPORAL_WINDOW_DAYS = 365
TEMPORAL_REFERENCE_FIELD = "verification_time"
OUTPUT_COLUMNS = [
    "url",
    "label",
    "source",
    "submission_time",
    "verification_time",
    "snapshot_timestamp",
    "temporal_age_days",
]


def prepare_temporal_recent_dataset() -> dict[str, Any]:
    source_fingerprints_before = protected_file_fingerprints()
    source_df, snapshot_manifest = load_and_validate_source_snapshot()
    recent_df, audit = build_recent_temporal_dataset(source_df, snapshot_manifest)
    monthly_distribution_df = monthly_distribution(recent_df)

    PHISHTANK_TEMPORAL_RECENT_365D_PATH.parent.mkdir(parents=True, exist_ok=True)
    PHISHTANK_TEMPORAL_RECENT_365D_PATH.write_text(
        recent_df.to_csv(index=False, lineterminator="\n"),
        encoding="utf-8",
    )
    TEMPORAL_RECENT_365D_MONTHLY_DISTRIBUTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEMPORAL_RECENT_365D_MONTHLY_DISTRIBUTION_PATH.write_text(
        monthly_distribution_df.to_csv(index=False, lineterminator="\n"),
        encoding="utf-8",
    )

    source_fingerprints_after = protected_file_fingerprints()
    if source_fingerprints_after != source_fingerprints_before:
        raise ValueError("Arquivos protegidos foram modificados durante a 12A.1.")

    manifest = build_recent_manifest(
        source_df=source_df,
        recent_df=recent_df,
        monthly_distribution_df=monthly_distribution_df,
        audit=audit,
        snapshot_manifest=snapshot_manifest,
        protected_before=source_fingerprints_before,
        protected_after=source_fingerprints_after,
    )
    save_manifest(manifest)
    validate_recent_manifest(manifest)

    print(
        "temporal_recent_365d: "
        f"final_rows={manifest['final_rows']} "
        f"arquivo={PHISHTANK_TEMPORAL_RECENT_365D_PATH}"
    )
    return manifest


def load_and_validate_source_snapshot() -> tuple[pd.DataFrame, dict[str, Any]]:
    if not TEMPORAL_SNAPSHOT_MANIFEST_PATH.exists():
        raise ValueError(f"Manifest da 12A ausente: {TEMPORAL_SNAPSHOT_MANIFEST_PATH}")
    if not PHISHTANK_TEMPORAL_FINAL_PATH.exists():
        raise ValueError(f"Snapshot temporal final ausente: {PHISHTANK_TEMPORAL_FINAL_PATH}")

    with open(TEMPORAL_SNAPSHOT_MANIFEST_PATH, "r", encoding="utf-8") as file:
        snapshot_manifest = json.load(file)

    expected_fingerprint = snapshot_manifest.get("processed_sha256")
    actual_fingerprint = artifact_sha256(PHISHTANK_TEMPORAL_FINAL_PATH)
    if actual_fingerprint != expected_fingerprint:
        raise ValueError(
            "Fingerprint do phishtank_temporal_final.csv diverge do manifest da 12A."
        )

    source_df = pd.read_csv(PHISHTANK_TEMPORAL_FINAL_PATH)
    validate_source_columns(source_df)
    return source_df, snapshot_manifest


def build_recent_temporal_dataset(
    source_df: pd.DataFrame,
    snapshot_manifest: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    snapshot_timestamp = pd.to_datetime(
        snapshot_manifest["snapshot_timestamp"],
        utc=True,
        errors="raise",
    )
    window_start = snapshot_timestamp - pd.Timedelta(days=TEMPORAL_WINDOW_DAYS)
    window_end = snapshot_timestamp

    working_df = source_df.copy()
    working_df["url"] = working_df["url"].apply(normalize_url)
    working_df["label"] = pd.to_numeric(working_df["label"], errors="raise").astype(int)
    validate_labels_only_one(working_df)
    verification_times = parse_timestamp_series(working_df[TEMPORAL_REFERENCE_FIELD])
    if verification_times.isna().any():
        raise ValueError("verification_time possui valores invalidos ou ausentes.")
    future_mask = verification_times > window_end
    if future_mask.any():
        raise ValueError("Dataset temporal contem verification_time posterior ao snapshot.")

    working_df["temporal_age_days"] = (
        (snapshot_timestamp - verification_times).dt.total_seconds() / 86400.0
    )
    window_mask = (
        (verification_times >= window_start)
        & (verification_times <= window_end)
    )
    recent_before_legitphish = working_df.loc[window_mask].copy().reset_index(drop=True)

    train_urls = read_url_set(TRAIN_DATA_PATH)
    validation_urls = read_url_set(VALIDATION_DATA_PATH)
    test_urls = read_url_set(TEST_DATA_PATH)
    legitphish_urls = read_url_set(EXTERNAL_DATA_PATH)

    overlap_train = int(recent_before_legitphish["url"].isin(train_urls).sum())
    overlap_validation = int(recent_before_legitphish["url"].isin(validation_urls).sum())
    overlap_test = int(recent_before_legitphish["url"].isin(test_urls).sum())
    if overlap_train or overlap_validation or overlap_test:
        raise ValueError("Conjunto temporal recente possui overlap com PhreshPhish.")

    legitphish_mask = recent_before_legitphish["url"].isin(legitphish_urls)
    overlap_legitphish_before = int(legitphish_mask.sum())
    filtered_df = recent_before_legitphish.loc[~legitphish_mask].copy().reset_index(drop=True)

    duplicate_rows = int(filtered_df["url"].duplicated().sum())
    if duplicate_rows:
        filtered_df = filtered_df.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    duplicate_rows_after = int(filtered_df["url"].duplicated().sum())
    overlap_legitphish_after = int(filtered_df["url"].isin(legitphish_urls).sum())

    validate_recent_dataset(filtered_df)
    audit = {
        "snapshot_timestamp": snapshot_timestamp.isoformat(),
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        "snapshot_final_rows": int(len(source_df)),
        "recent_rows_before_legitphish_filter": int(len(recent_before_legitphish)),
        "recent_365d_after_legitphish_filter": int(len(filtered_df)),
        "overlap_legitphish_before_filter": overlap_legitphish_before,
        "legitphish_overlap_removed": overlap_legitphish_before,
        "rows_removed_legitphish": overlap_legitphish_before,
        "overlap_legitphish_after_filter": overlap_legitphish_after,
        "duplicate_rows": duplicate_rows,
        "duplicate_rows_after_filter": duplicate_rows_after,
        "overlap_train": overlap_train,
        "overlap_validation": overlap_validation,
        "overlap_test": overlap_test,
        "small_temporal_sample_warning": bool(len(filtered_df) < 1000),
    }
    return filtered_df[OUTPUT_COLUMNS], audit


def validate_source_columns(df: pd.DataFrame) -> None:
    missing = set(OUTPUT_COLUMNS[:-1]) - set(df.columns)
    if missing:
        raise ValueError(f"Snapshot temporal final sem colunas obrigatorias: {sorted(missing)}")


def validate_labels_only_one(df: pd.DataFrame) -> None:
    labels = set(df["label"].astype(int).unique().tolist())
    if labels != {1}:
        raise ValueError(f"Dataset temporal recente deve conter apenas label=1: {labels}")


def validate_recent_dataset(df: pd.DataFrame) -> None:
    validate_labels_only_one(df)
    if df["url"].duplicated().any():
        raise ValueError("Dataset temporal recente contem URLs duplicadas.")
    if not ((df["temporal_age_days"] >= 0) & (df["temporal_age_days"] <= TEMPORAL_WINDOW_DAYS)).all():
        raise ValueError("temporal_age_days fora da janela [0, 365].")
    for name, path in [
        ("train", TRAIN_DATA_PATH),
        ("validation", VALIDATION_DATA_PATH),
        ("test", TEST_DATA_PATH),
        ("legitphish", EXTERNAL_DATA_PATH),
    ]:
        overlap = int(df["url"].isin(read_url_set(path)).sum())
        if overlap:
            raise ValueError(f"Dataset temporal recente possui overlap com {name}.")


def monthly_distribution(df: pd.DataFrame) -> pd.DataFrame:
    verification_times = parse_timestamp_series(df[TEMPORAL_REFERENCE_FIELD])
    distribution = (
        verification_times.dt.strftime("%Y-%m")
        .value_counts()
        .sort_index()
        .rename_axis("year_month")
        .reset_index(name="url_count")
    )
    return distribution


def build_recent_manifest(
    source_df: pd.DataFrame,
    recent_df: pd.DataFrame,
    monthly_distribution_df: pd.DataFrame,
    audit: dict[str, Any],
    snapshot_manifest: dict[str, Any],
    protected_before: dict[str, str],
    protected_after: dict[str, str],
) -> dict[str, Any]:
    verification_times = parse_timestamp_series(recent_df["verification_time"])
    submission_times = parse_timestamp_series(recent_df["submission_time"])
    validation_errors = validation_errors_for_recent(recent_df, audit)
    processed_sha256 = artifact_sha256(PHISHTANK_TEMPORAL_RECENT_365D_PATH)
    monthly_sha256 = artifact_sha256(TEMPORAL_RECENT_365D_MONTHLY_DISTRIBUTION_PATH)
    return {
        "source": "PhishTank",
        "source_snapshot_file": str(PHISHTANK_TEMPORAL_FINAL_PATH),
        "source_snapshot_fingerprint": artifact_sha256(PHISHTANK_TEMPORAL_FINAL_PATH),
        "expected_source_snapshot_fingerprint": snapshot_manifest.get("processed_sha256"),
        "snapshot_timestamp": audit["snapshot_timestamp"],
        "temporal_reference_field": TEMPORAL_REFERENCE_FIELD,
        "temporal_window_days": TEMPORAL_WINDOW_DAYS,
        "window_start": audit["window_start"],
        "window_end": audit["window_end"],
        "snapshot_final_rows": int(len(source_df)),
        "recent_rows_before_legitphish_filter": audit["recent_rows_before_legitphish_filter"],
        "recent_365d_before_legitphish_filter": audit["recent_rows_before_legitphish_filter"],
        "recent_365d_after_legitphish_filter": audit["recent_365d_after_legitphish_filter"],
        "overlap_legitphish_before_filter": audit["overlap_legitphish_before_filter"],
        "legitphish_overlap_removed": audit["legitphish_overlap_removed"],
        "rows_removed_legitphish": audit["rows_removed_legitphish"],
        "overlap_legitphish_after_filter": audit["overlap_legitphish_after_filter"],
        "final_rows": int(len(recent_df)),
        "duplicate_rows": audit["duplicate_rows_after_filter"],
        "duplicate_rows_removed_after_filter": audit["duplicate_rows"],
        "overlap_train": audit["overlap_train"],
        "overlap_validation": audit["overlap_validation"],
        "overlap_test": audit["overlap_test"],
        "overlap_legitphish": audit["overlap_legitphish_after_filter"],
        "min_submission_time": _iso_or_none(submission_times.min()),
        "max_submission_time": _iso_or_none(submission_times.max()),
        "min_verification_time": _iso_or_none(verification_times.min()),
        "max_verification_time": _iso_or_none(verification_times.max()),
        "median_verification_time": _iso_or_none(verification_times.median()),
        "mean_temporal_age_days": float(recent_df["temporal_age_days"].mean()),
        "median_temporal_age_days": float(recent_df["temporal_age_days"].median()),
        "min_temporal_age_days": float(recent_df["temporal_age_days"].min()),
        "max_temporal_age_days": float(recent_df["temporal_age_days"].max()),
        "monthly_distribution_file": str(TEMPORAL_RECENT_365D_MONTHLY_DISTRIBUTION_PATH),
        "monthly_distribution_sha256": monthly_sha256,
        "monthly_distribution_month_count": int(len(monthly_distribution_df)),
        "small_temporal_sample_warning": audit["small_temporal_sample_warning"],
        "processed_file": str(PHISHTANK_TEMPORAL_RECENT_365D_PATH),
        "processed_sha256": processed_sha256,
        "protected_fingerprints_before": protected_before,
        "protected_fingerprints_after": protected_after,
        "protected_fingerprints_preserved": protected_before == protected_after,
        "validation_passed": not validation_errors,
        "validation_errors": validation_errors,
    }


def validation_errors_for_recent(
    recent_df: pd.DataFrame,
    audit: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    if len(recent_df) < 1000 and not audit["small_temporal_sample_warning"]:
        errors.append("small_temporal_sample_warning deveria ser true.")
    if len(recent_df) >= 1000 and audit["small_temporal_sample_warning"]:
        errors.append("small_temporal_sample_warning deveria ser false.")
    if audit["overlap_train"] or audit["overlap_validation"] or audit["overlap_test"]:
        errors.append("overlap com PhreshPhish deve ser zero.")
    if audit["overlap_legitphish_after_filter"] != 0:
        errors.append("overlap final com LegitPhish deve ser zero.")
    if audit["duplicate_rows_after_filter"] != 0:
        errors.append("duplicatas finais devem ser zero.")
    if set(recent_df["label"].astype(int).unique().tolist()) != {1}:
        errors.append("labels finais devem ser {1}.")
    if not ((recent_df["temporal_age_days"] >= 0) & (recent_df["temporal_age_days"] <= TEMPORAL_WINDOW_DAYS)).all():
        errors.append("temporal_age_days fora de [0, 365].")
    return errors


def protected_file_fingerprints() -> dict[str, str]:
    paths = [
        TRAIN_DATA_PATH,
        VALIDATION_DATA_PATH,
        TEST_DATA_PATH,
        EXTERNAL_DATA_PATH,
        PHISHTANK_TEMPORAL_FINAL_PATH,
    ]
    return {str(path): artifact_sha256(path) for path in paths}


def save_manifest(manifest: dict[str, Any]) -> None:
    TEMPORAL_RECENT_365D_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TEMPORAL_RECENT_365D_MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)


def validate_recent_manifest(manifest: dict[str, Any]) -> None:
    if not manifest["validation_passed"]:
        raise ValueError(
            "Validacao temporal recente falhou: "
            + "; ".join(manifest["validation_errors"])
        )


def _iso_or_none(value) -> str | None:
    if pd.isna(value):
        return None
    return value.isoformat()


if __name__ == "__main__":
    prepare_temporal_recent_dataset()
