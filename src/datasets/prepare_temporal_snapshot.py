from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd

from src.config import (
    EXTERNAL_DATA_PATH,
    PHISHTANK_SNAPSHOTS_RAW_DIR,
    PHISHTANK_TEMPORAL_FINAL_PATH,
    PHISHTANK_TEMPORAL_SNAPSHOT_PATH,
    PHISHTANK_TEMPORAL_SOURCE_URL,
    TEMPORAL_SNAPSHOT_MANIFEST_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
)
from src.datasets.preprocessing import normalize_url
from src.training.results_registry import artifact_sha256


SOURCE_NAME = "PhishTank"
SOURCE_FORMAT = "csv"
RECENCY_WARNING_DAYS = 30.0
USER_AGENT = "phishing-url-tcc/1.0 (+snapshot-temporal)"
REQUIRED_RAW_COLUMNS = {
    "url",
    "submission_time",
    "verification_time",
}
OUTPUT_COLUMNS = [
    "url",
    "label",
    "source",
    "submission_time",
    "verification_time",
    "snapshot_timestamp",
]


def prepare_temporal_snapshot() -> dict[str, Any]:
    snapshot_timestamp = utc_now_iso()
    raw_path = download_phishtank_snapshot(
        source_url=PHISHTANK_TEMPORAL_SOURCE_URL,
        snapshot_timestamp=snapshot_timestamp,
        output_dir=PHISHTANK_SNAPSHOTS_RAW_DIR,
    )

    raw_df = pd.read_csv(raw_path)
    snapshot_df = normalize_phishtank_raw(raw_df, snapshot_timestamp)
    final_df, audit = build_temporal_final(snapshot_df)

    PHISHTANK_TEMPORAL_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    snapshot_df.to_csv(PHISHTANK_TEMPORAL_SNAPSHOT_PATH, index=False)
    final_df.to_csv(PHISHTANK_TEMPORAL_FINAL_PATH, index=False)

    manifest = build_manifest(
        raw_path=raw_path,
        raw_df=raw_df,
        snapshot_df=snapshot_df,
        final_df=final_df,
        audit=audit,
        snapshot_timestamp=snapshot_timestamp,
    )
    save_manifest(manifest)
    validate_manifest(manifest)

    print(
        "temporal_snapshot: "
        f"raw_rows={manifest['raw_rows']} final_rows={manifest['final_rows']} "
        f"arquivo={PHISHTANK_TEMPORAL_FINAL_PATH}"
    )
    return manifest


def download_phishtank_snapshot(
    source_url: str,
    snapshot_timestamp: str,
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp_for_name = timestamp_for_filename(snapshot_timestamp)
    output_path = output_dir / f"phishtank_{timestamp_for_name}_raw.csv"
    request = Request(source_url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=180) as response:
        content = response.read()
    output_path.write_bytes(content)
    return output_path


def normalize_phishtank_raw(
    raw_df: pd.DataFrame,
    snapshot_timestamp: str,
) -> pd.DataFrame:
    missing_columns = REQUIRED_RAW_COLUMNS - set(raw_df.columns)
    if missing_columns:
        raise ValueError(f"Raw PhishTank sem colunas obrigatorias: {sorted(missing_columns)}")

    filtered_df = raw_df.copy()
    if "verified" in filtered_df.columns:
        filtered_df = filtered_df[
            filtered_df["verified"].astype(str).str.strip().str.lower() == "yes"
        ].copy()
    if "online" in filtered_df.columns:
        filtered_df = filtered_df[
            filtered_df["online"].astype(str).str.strip().str.lower() == "yes"
        ].copy()

    output_df = pd.DataFrame(
        {
            "url": filtered_df["url"].apply(normalize_url),
            "label": 1,
            "source": SOURCE_NAME,
            "submission_time": filtered_df["submission_time"],
            "verification_time": filtered_df["verification_time"],
            "snapshot_timestamp": snapshot_timestamp,
        }
    )
    output_df = output_df[output_df["url"] != ""].reset_index(drop=True)
    validate_labels(output_df)
    return output_df[OUTPUT_COLUMNS]


def build_temporal_final(snapshot_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    validate_labels(snapshot_df)
    normalized_df = snapshot_df.copy()
    normalized_df["url"] = normalized_df["url"].apply(normalize_url)
    normalized_df = normalized_df[normalized_df["url"] != ""].reset_index(drop=True)

    total_rows = int(len(normalized_df))
    unique_urls = int(normalized_df["url"].nunique())
    deduplicated_df = normalized_df.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    duplicates_removed = int(total_rows - len(deduplicated_df))

    train_urls = read_url_set(TRAIN_DATA_PATH)
    validation_urls = read_url_set(VALIDATION_DATA_PATH)
    test_urls = read_url_set(TEST_DATA_PATH)
    legitphish_urls = read_url_set(EXTERNAL_DATA_PATH)

    overlap_train_mask = deduplicated_df["url"].isin(train_urls)
    overlap_validation_mask = deduplicated_df["url"].isin(validation_urls)
    overlap_test_mask = deduplicated_df["url"].isin(test_urls)
    internal_overlap_mask = (
        overlap_train_mask | overlap_validation_mask | overlap_test_mask
    )

    final_df = deduplicated_df.loc[~internal_overlap_mask].copy().reset_index(drop=True)
    overlap_legitphish_count = int(final_df["url"].isin(legitphish_urls).sum())

    audit = {
        "total_rows": total_rows,
        "unique_urls": unique_urls,
        "duplicates_removed": duplicates_removed,
        "overlap_train": int(overlap_train_mask.sum()),
        "overlap_validation": int(overlap_validation_mask.sum()),
        "overlap_test": int(overlap_test_mask.sum()),
        "overlap_total": int(internal_overlap_mask.sum()),
        "rows_removed_due_to_overlap": int(internal_overlap_mask.sum()),
        "overlap_legitphish": overlap_legitphish_count > 0,
        "overlap_legitphish_count": overlap_legitphish_count,
    }
    if audit["overlap_total"] and any(
        final_df["url"].isin(urls).any()
        for urls in [train_urls, validation_urls, test_urls]
    ):
        raise ValueError("Dataset temporal final ainda possui overlap com PhreshPhish.")
    validate_labels(final_df)
    return final_df[OUTPUT_COLUMNS], audit


def build_manifest(
    raw_path: Path,
    raw_df: pd.DataFrame,
    snapshot_df: pd.DataFrame,
    final_df: pd.DataFrame,
    audit: dict[str, Any],
    snapshot_timestamp: str,
) -> dict[str, Any]:
    submission_range = timestamp_range(snapshot_df["submission_time"])
    verification_range = timestamp_range(snapshot_df["verification_time"])
    latest_event_timestamp = latest_timestamp(
        [submission_range["max"], verification_range["max"]]
    )
    age_days = age_days_at_snapshot(latest_event_timestamp, snapshot_timestamp)
    validation_errors = validate_temporal_outputs(final_df, audit)

    return {
        "source": SOURCE_NAME,
        "source_url": PHISHTANK_TEMPORAL_SOURCE_URL,
        "source_format": SOURCE_FORMAT,
        "snapshot_timestamp": snapshot_timestamp,
        "download_timestamp_utc": snapshot_timestamp,
        "raw_file": str(raw_path),
        "raw_file_name": raw_path.name,
        "raw_sha256": artifact_sha256(raw_path),
        "snapshot_file": str(PHISHTANK_TEMPORAL_SNAPSHOT_PATH),
        "snapshot_sha256": artifact_sha256(PHISHTANK_TEMPORAL_SNAPSHOT_PATH),
        "processed_file": str(PHISHTANK_TEMPORAL_FINAL_PATH),
        "processed_sha256": artifact_sha256(PHISHTANK_TEMPORAL_FINAL_PATH),
        "raw_rows": int(len(raw_df)),
        "snapshot_rows": int(len(snapshot_df)),
        "final_rows": int(len(final_df)),
        "unique_urls": int(audit["unique_urls"]),
        "duplicates_removed": int(audit["duplicates_removed"]),
        "min_submission_time": submission_range["min"],
        "max_submission_time": submission_range["max"],
        "min_verification_time": verification_range["min"],
        "max_verification_time": verification_range["max"],
        "latest_event_timestamp": latest_event_timestamp,
        "age_days_at_snapshot": age_days,
        "temporal_recency_warning": (
            True if age_days is None else bool(age_days > RECENCY_WARNING_DAYS)
        ),
        "overlap_train": int(audit["overlap_train"]),
        "overlap_validation": int(audit["overlap_validation"]),
        "overlap_test": int(audit["overlap_test"]),
        "overlap_total": int(audit["overlap_total"]),
        "rows_removed_due_to_overlap": int(audit["rows_removed_due_to_overlap"]),
        "overlap_legitphish": bool(audit["overlap_legitphish"]),
        "overlap_legitphish_count": int(audit["overlap_legitphish_count"]),
        "recency_warning_threshold_days": RECENCY_WARNING_DAYS,
        "validation_passed": not validation_errors,
        "validation_errors": validation_errors,
    }


def timestamp_range(values: pd.Series) -> dict[str, str | None]:
    parsed = parse_timestamp_series(values)
    valid = parsed.dropna()
    if valid.empty:
        return {"min": None, "max": None}
    return {
        "min": valid.min().isoformat(),
        "max": valid.max().isoformat(),
    }


def latest_timestamp(timestamps: list[str | None]) -> str | None:
    parsed_values = parse_timestamp_series(pd.Series([value for value in timestamps if value]))
    valid = parsed_values.dropna()
    if valid.empty:
        return None
    return valid.max().isoformat()


def age_days_at_snapshot(
    latest_event_timestamp: str | None,
    snapshot_timestamp: str,
) -> float | None:
    if latest_event_timestamp is None:
        return None
    latest = pd.to_datetime(latest_event_timestamp, utc=True, errors="coerce")
    snapshot = pd.to_datetime(snapshot_timestamp, utc=True, errors="raise")
    if pd.isna(latest):
        return None
    return float((snapshot - latest).total_seconds() / 86400.0)


def parse_timestamp_series(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, utc=True, errors="coerce")


def read_url_set(path: Path) -> set[str]:
    df = pd.read_csv(path, usecols=["url"])
    return set(df["url"].apply(normalize_url).tolist())


def validate_labels(df: pd.DataFrame) -> None:
    labels = set(pd.to_numeric(df["label"], errors="coerce").dropna().astype(int).unique())
    if labels != {1}:
        raise ValueError(f"Dataset temporal deve conter apenas label=1, encontrou {labels}.")


def validate_temporal_outputs(
    final_df: pd.DataFrame,
    audit: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    if set(final_df["label"].astype(int).unique()) != {1}:
        errors.append("labels finais diferem de {1}.")
    if final_df["url"].duplicated().any():
        errors.append("dataset temporal final contem URLs duplicadas.")
    if audit["overlap_total"] != audit["rows_removed_due_to_overlap"]:
        errors.append("contagem de overlap interno inconsistente.")
    for path in [TRAIN_DATA_PATH, VALIDATION_DATA_PATH, TEST_DATA_PATH]:
        if final_df["url"].isin(read_url_set(path)).any():
            errors.append(f"dataset temporal final possui overlap com {path.name}.")
    return errors


def save_manifest(manifest: dict[str, Any]) -> None:
    TEMPORAL_SNAPSHOT_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TEMPORAL_SNAPSHOT_MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)


def validate_manifest(manifest: dict[str, Any]) -> None:
    if not manifest["validation_passed"]:
        raise ValueError(
            "Validacao temporal falhou: " + "; ".join(manifest["validation_errors"])
        )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def timestamp_for_filename(timestamp: str) -> str:
    parsed = pd.to_datetime(timestamp, utc=True, errors="raise")
    return parsed.strftime("%Y%m%dT%H%M%SZ")

if __name__ == "__main__":
    prepare_temporal_snapshot()
