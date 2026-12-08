from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_numeric_dtype

from src.config import (
    EXTERNAL_DATA_PATH,
    EXTERNAL_LEXICAL_FEATURES_PATH,
    LEXICAL_FEATURES_VALIDATION_REPORT_PATH,
    RANDOM_STATE,
    TEMPORAL_DATA_PATH,
    TEMPORAL_LEXICAL_FEATURES_PATH,
    TEST_DATA_PATH,
    TEST_LEXICAL_FEATURES_PATH,
    TRAIN_DATA_PATH,
    TRAIN_LEXICAL_FEATURES_PATH,
    VALIDATION_DATA_PATH,
    VALIDATION_LEXICAL_FEATURES_PATH,
)
from src.features.generate_lexical_features import METADATA_COLUMNS
from src.features.lexical_features import (
    BINARY_FEATURE_NAMES,
    COUNT_FEATURE_NAMES,
    LEXICAL_FEATURE_NAMES,
    extract_lexical_features,
)


SPLIT_FEATURE_PAIRS = {
    "train": (TRAIN_DATA_PATH, TRAIN_LEXICAL_FEATURES_PATH),
    "validation": (VALIDATION_DATA_PATH, VALIDATION_LEXICAL_FEATURES_PATH),
    "test": (TEST_DATA_PATH, TEST_LEXICAL_FEATURES_PATH),
    "external_legitphish": (EXTERNAL_DATA_PATH, EXTERNAL_LEXICAL_FEATURES_PATH),
    "temporal_phishtank": (TEMPORAL_DATA_PATH, TEMPORAL_LEXICAL_FEATURES_PATH),
}


class LexicalFeatureValidationError(ValueError):
    """Erro de validacao das features lexicais."""


def validate_lexical_feature_files() -> dict[str, Any]:
    report = _empty_report()
    errors: list[str] = []
    expected_columns = METADATA_COLUMNS + LEXICAL_FEATURE_NAMES

    for dataset_name, (split_path, feature_path) in SPLIT_FEATURE_PAIRS.items():
        if not split_path.exists():
            errors.append(f"Split ausente para {dataset_name}: {split_path}")
            continue
        if not feature_path.exists():
            errors.append(f"Arquivo de features ausente para {dataset_name}: {feature_path}")
            continue

        split_df = pd.read_csv(split_path)
        feature_df = pd.read_csv(feature_path)

        dataset_errors = _validate_dataset(
            dataset_name,
            split_df,
            feature_df,
            expected_columns,
            report,
        )
        errors.extend(dataset_errors)

    report["validation_errors"] = errors
    report["validation_passed"] = not errors
    _save_report(report)

    if errors:
        raise LexicalFeatureValidationError(
            "Validacao das features lexicais falhou:\n- " + "\n- ".join(errors)
        )

    print("Validacao das features lexicais concluida com sucesso.")
    print(f"Relatorio salvo em: {LEXICAL_FEATURES_VALIDATION_REPORT_PATH}")
    return report


def _empty_report() -> dict[str, Any]:
    return {
        "feature_names": LEXICAL_FEATURE_NAMES,
        "feature_count": len(LEXICAL_FEATURE_NAMES),
        "datasets": {},
        "value_ranges": {},
        "binary_feature_validation": {},
        "integer_feature_validation": {},
        "float_feature_validation": {},
        "determinism_check": {},
        "metadata_preservation": {},
        "fingerprints": {},
        "validation_errors": [],
        "validation_passed": False,
    }


def _validate_dataset(
    dataset_name: str,
    split_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    expected_columns: list[str],
    report: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    feature_values = feature_df[LEXICAL_FEATURE_NAMES] if set(LEXICAL_FEATURE_NAMES).issubset(feature_df.columns) else pd.DataFrame()

    all_numeric = _all_numeric(feature_values) if not feature_values.empty else False
    infinite_count = _count_infinite_values(feature_values) if all_numeric else None

    report["datasets"][dataset_name] = {
        "split_rows": int(len(split_df)),
        "feature_rows": int(len(feature_df)),
        "feature_columns": feature_df.columns.tolist(),
        "expected_columns": expected_columns,
        "missing_features": sorted(set(LEXICAL_FEATURE_NAMES) - set(feature_df.columns)),
        "extra_columns": [column for column in feature_df.columns if column not in expected_columns],
        "column_order_matches": feature_df.columns.tolist() == expected_columns,
        "feature_missing_values": int(feature_values.isna().sum().sum()) if not feature_values.empty else None,
        "feature_infinite_values": infinite_count,
        "all_feature_columns_numeric": all_numeric,
    }

    if len(feature_df) != len(split_df):
        errors.append(
            f"{dataset_name}: quantidade de linhas difere do split "
            f"({len(feature_df)} != {len(split_df)})."
        )

    if feature_df.columns.tolist() != expected_columns:
        errors.append(f"{dataset_name}: schema ou ordem de colunas invalido.")

    if feature_values.empty:
        errors.append(f"{dataset_name}: features obrigatorias ausentes.")
        return errors

    metadata_errors = _validate_metadata_preservation(dataset_name, split_df, feature_df, report)
    errors.extend(metadata_errors)

    if feature_values.isna().any().any():
        errors.append(f"{dataset_name}: features contem valores ausentes.")

    if not all_numeric:
        non_numeric_columns = [
            column
            for column in LEXICAL_FEATURE_NAMES
            if not is_numeric_dtype(feature_values[column])
        ]
        errors.append(
            f"{dataset_name}: features nao numericas encontradas: {non_numeric_columns}."
        )
        return errors

    if infinite_count:
        errors.append(f"{dataset_name}: features contem {infinite_count} valores infinitos.")

    errors.extend(_validate_feature_ranges(dataset_name, feature_values, report))
    errors.extend(_validate_determinism(dataset_name, feature_df, report))

    report["value_ranges"][dataset_name] = _feature_statistics(feature_values)
    report["fingerprints"][dataset_name] = _fingerprint_features(feature_values)

    return errors


def _validate_metadata_preservation(
    dataset_name: str,
    split_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    report: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    metadata_report: dict[str, Any] = {}

    for column in METADATA_COLUMNS:
        if column not in split_df.columns or column not in feature_df.columns:
            metadata_report[column] = False
            errors.append(f"{dataset_name}: coluna de metadado ausente: {column}.")
            continue

        split_values = split_df[column].fillna("<NA>").astype(str).tolist()
        feature_values = feature_df[column].fillna("<NA>").astype(str).tolist()
        matches = split_values == feature_values
        metadata_report[column] = matches
        if not matches:
            errors.append(f"{dataset_name}: coluna {column} nao foi preservada.")

    report["metadata_preservation"][dataset_name] = metadata_report
    return errors


def _validate_feature_ranges(
    dataset_name: str,
    feature_values: pd.DataFrame,
    report: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    binary_report: dict[str, Any] = {}
    integer_report: dict[str, Any] = {}
    float_report: dict[str, Any] = {}

    for feature_name in BINARY_FEATURE_NAMES:
        series = feature_values[feature_name]
        values = set(series.dropna().unique().tolist())
        integer_values = _series_has_only_integer_values(series)
        binary_values = values.issubset({0, 1})
        valid = integer_values and binary_values
        binary_report[feature_name] = {
            "values": sorted(int(value) for value in values),
            "integer_values": integer_values,
            "binary_values": binary_values,
            "passed": valid,
        }
        if not valid:
            errors.append(
                f"{dataset_name}: {feature_name} deve conter apenas inteiros 0/1."
            )

    report["binary_feature_validation"][dataset_name] = binary_report

    for feature_name in COUNT_FEATURE_NAMES:
        series = feature_values[feature_name]
        integer_values = _series_has_only_integer_values(series)
        non_negative = bool((series >= 0).all())
        integer_report[feature_name] = {
            "integer_values": integer_values,
            "non_negative": non_negative,
            "passed": integer_values and non_negative,
        }
        if not integer_values:
            errors.append(f"{dataset_name}: {feature_name} contem valores fracionarios.")
        if not non_negative:
            errors.append(f"{dataset_name}: {feature_name} contem valores negativos.")

    report["integer_feature_validation"][dataset_name] = integer_report

    for feature_name in ["digit_ratio", "url_entropy"]:
        series = feature_values[feature_name]
        finite = bool(np.isfinite(series.to_numpy(dtype=float)).all())
        float_dtype = bool(is_float_dtype(series))
        non_negative = bool((series >= 0).all())
        float_report[feature_name] = {
            "float_dtype": float_dtype,
            "finite": finite,
            "non_negative": non_negative,
            "passed": float_dtype and finite and non_negative,
        }
        if not float_dtype:
            errors.append(f"{dataset_name}: {feature_name} deve permanecer float.")
        if not finite:
            errors.append(f"{dataset_name}: {feature_name} contem valores nao finitos.")
        if not non_negative:
            errors.append(f"{dataset_name}: {feature_name} contem valores negativos.")

    report["float_feature_validation"][dataset_name] = float_report

    if ((feature_values["digit_ratio"] < 0) | (feature_values["digit_ratio"] > 1)).any():
        errors.append(f"{dataset_name}: digit_ratio fora do intervalo [0, 1].")

    if (
        (feature_values["suspicious_term_count"] < 0)
        | (feature_values["suspicious_term_count"] > 5)
    ).any():
        errors.append(
            f"{dataset_name}: suspicious_term_count fora do intervalo [0, 5]."
        )

    finite_matrix = np.isfinite(feature_values.to_numpy(dtype=float))
    if not finite_matrix.all():
        errors.append(f"{dataset_name}: ha valores nao finitos nas features.")

    return errors


def _validate_determinism(
    dataset_name: str,
    feature_df: pd.DataFrame,
    report: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    sample_size = min(100, len(feature_df))
    sample_df = feature_df.sample(n=sample_size, random_state=RANDOM_STATE)
    recomputed_rows = [
        extract_lexical_features(url)
        for url in sample_df["url"].tolist()
    ]
    recomputed_df = pd.DataFrame(recomputed_rows, columns=LEXICAL_FEATURE_NAMES)
    saved_df = sample_df[LEXICAL_FEATURE_NAMES].reset_index(drop=True)
    repeated_df = pd.DataFrame(
        [extract_lexical_features(url) for url in sample_df["url"].tolist()],
        columns=LEXICAL_FEATURE_NAMES,
    )

    recomputed_matches_saved = _feature_frames_equal(saved_df, recomputed_df)
    repeated_matches = _feature_frames_equal(recomputed_df, repeated_df)

    report["determinism_check"][dataset_name] = {
        "sample_size": int(sample_size),
        "random_state": RANDOM_STATE,
        "recomputed_matches_saved_csv": recomputed_matches_saved,
        "repeated_extraction_matches": repeated_matches,
        "uses_only_url_confirmed_by_recomputation": recomputed_matches_saved,
    }

    if not recomputed_matches_saved:
        errors.append(f"{dataset_name}: recomputacao deterministica difere do CSV.")
    if not repeated_matches:
        errors.append(f"{dataset_name}: chamadas repetidas produziram features diferentes.")

    return errors


def _feature_frames_equal(left_df: pd.DataFrame, right_df: pd.DataFrame) -> bool:
    left_values = left_df[LEXICAL_FEATURE_NAMES].to_numpy(dtype=float)
    right_values = right_df[LEXICAL_FEATURE_NAMES].to_numpy(dtype=float)
    return bool(np.allclose(left_values, right_values, rtol=0, atol=1e-12))


def _feature_statistics(feature_values: pd.DataFrame) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for feature_name in LEXICAL_FEATURE_NAMES:
        series = feature_values[feature_name]
        stats[feature_name] = {
            "min": _as_float(series.min()),
            "max": _as_float(series.max()),
            "mean": _as_float(series.mean()),
            "median": _as_float(series.median()),
            "std": _as_float(series.std(ddof=0)),
        }
    return stats


def _fingerprint_features(feature_values: pd.DataFrame) -> str:
    csv_bytes = feature_values[LEXICAL_FEATURE_NAMES].to_csv(
        index=False,
        lineterminator="\n",
    ).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def _count_infinite_values(feature_values: pd.DataFrame) -> int:
    if feature_values.empty:
        return 0
    numeric_values = feature_values.to_numpy(dtype=float)
    return int(np.isinf(numeric_values).sum())


def _all_numeric(feature_values: pd.DataFrame) -> bool:
    return all(is_numeric_dtype(feature_values[column]) for column in feature_values.columns)


def _series_has_only_integer_values(series: pd.Series) -> bool:
    values = series.dropna().to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return False
    return bool(np.allclose(values, np.round(values), rtol=0, atol=0))


def _as_float(value) -> float:
    if pd.isna(value):
        return 0.0
    return float(value)


def _save_report(report: dict[str, Any]) -> None:
    LEXICAL_FEATURES_VALIDATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LEXICAL_FEATURES_VALIDATION_REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    try:
        validate_lexical_feature_files()
    except LexicalFeatureValidationError as exc:
        print(exc)
        raise SystemExit(1) from exc
    except Exception as exc:
        report = _empty_report()
        report["validation_errors"] = [str(exc)]
        report["validation_passed"] = False
        _save_report(report)
        print(exc)
        raise SystemExit(1) from exc
