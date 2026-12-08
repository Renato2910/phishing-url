from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.config import (
    EXTERNAL_DATA_PATH,
    PHISHTANK_TEMPORAL_RECENT_365D_PATH,
    PHISHTANK_TEMPORAL_RECENT_LEXICAL_FEATURES_PATH,
    PHISHTANK_TEMPORAL_RECENT_TFIDF_FEATURES_PATH,
    TEMPORAL_FEATURES_MANIFEST_PATH,
    TEMPORAL_RECENT_365D_MANIFEST_PATH,
    TEST_DATA_PATH,
    TFIDF_VECTORIZER_PATH,
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
)
from src.features.lexical_features import LEXICAL_FEATURE_NAMES, LexicalFeatureExtractor
from src.datasets.prepare_temporal_recent_dataset import TEMPORAL_WINDOW_DAYS
from src.datasets.prepare_temporal_snapshot import parse_timestamp_series, read_url_set
from src.training.results_registry import artifact_sha256
from src.features.tfidf_features import (
    TFIDF_ANALYZER,
    TFIDF_DTYPE,
    TFIDF_LOWERCASE,
    TFIDF_MAX_DF,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_NORM,
    TFIDF_SUBLINEAR_TF,
    idf_fingerprint,
    sparse_matrix_fingerprint,
    sparse_matrix_stats,
    vocabulary_fingerprint,
)


def generate_temporal_features() -> dict[str, Any]:
    temporal_df, recent_manifest = load_and_validate_temporal_dataset()
    temporal_dataset_fingerprint = artifact_sha256(PHISHTANK_TEMPORAL_RECENT_365D_PATH)

    start = time.perf_counter()
    lexical_df = build_temporal_lexical_features(temporal_df)
    lexical_time = time.perf_counter() - start
    PHISHTANK_TEMPORAL_RECENT_LEXICAL_FEATURES_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    lexical_df.to_csv(PHISHTANK_TEMPORAL_RECENT_LEXICAL_FEATURES_PATH, index=False)

    vectorizer = joblib.load(TFIDF_VECTORIZER_PATH)
    vectorizer_validation = validate_vectorizer_configuration(vectorizer)
    start = time.perf_counter()
    X_temporal = vectorizer.transform(temporal_df["url"].tolist()).tocsr()
    tfidf_time = time.perf_counter() - start
    validate_tfidf_matrix(X_temporal, row_count=len(temporal_df), vocabulary_size=len(vectorizer.vocabulary_))
    sparse.save_npz(PHISHTANK_TEMPORAL_RECENT_TFIDF_FEATURES_PATH, X_temporal)

    manifest = build_temporal_features_manifest(
        temporal_df=temporal_df,
        recent_manifest=recent_manifest,
        temporal_dataset_fingerprint=temporal_dataset_fingerprint,
        lexical_df=lexical_df,
        X_temporal=X_temporal,
        vectorizer=vectorizer,
        vectorizer_validation=vectorizer_validation,
        lexical_time=lexical_time,
        tfidf_time=tfidf_time,
    )
    save_manifest(manifest)
    validate_manifest(manifest)
    print(
        "temporal_features: "
        f"rows={manifest['row_count']} lexical={PHISHTANK_TEMPORAL_RECENT_LEXICAL_FEATURES_PATH} "
        f"tfidf={PHISHTANK_TEMPORAL_RECENT_TFIDF_FEATURES_PATH}"
    )
    return manifest


def load_and_validate_temporal_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    with open(TEMPORAL_RECENT_365D_MANIFEST_PATH, "r", encoding="utf-8") as file:
        recent_manifest = json.load(file)
    if not recent_manifest.get("validation_passed"):
        raise ValueError("Manifest temporal 365d nao esta validado.")
    expected_fingerprint = recent_manifest["processed_sha256"]
    actual_fingerprint = artifact_sha256(PHISHTANK_TEMPORAL_RECENT_365D_PATH)
    if actual_fingerprint != expected_fingerprint:
        raise ValueError("Fingerprint do dataset temporal 365d diverge do manifest.")

    temporal_df = pd.read_csv(PHISHTANK_TEMPORAL_RECENT_365D_PATH)
    validate_temporal_dataset(temporal_df, recent_manifest)
    return temporal_df, recent_manifest


def validate_temporal_dataset(
    temporal_df: pd.DataFrame,
    recent_manifest: dict[str, Any],
) -> None:
    required = {
        "url",
        "label",
        "source",
        "submission_time",
        "verification_time",
        "snapshot_timestamp",
        "temporal_age_days",
    }
    missing = required - set(temporal_df.columns)
    if missing:
        raise ValueError(f"Dataset temporal sem colunas obrigatorias: {sorted(missing)}")
    if set(temporal_df["label"].astype(int).unique().tolist()) != {1}:
        raise ValueError("Dataset temporal deve conter somente label=1.")
    if temporal_df["url"].duplicated().any():
        raise ValueError("Dataset temporal contem URLs duplicadas.")
    if not ((temporal_df["temporal_age_days"] >= 0) & (temporal_df["temporal_age_days"] <= TEMPORAL_WINDOW_DAYS)).all():
        raise ValueError("temporal_age_days fora da janela congelada.")
    verification_times = parse_timestamp_series(temporal_df["verification_time"])
    window_start = pd.to_datetime(recent_manifest["window_start"], utc=True, errors="raise")
    window_end = pd.to_datetime(recent_manifest["window_end"], utc=True, errors="raise")
    if ((verification_times < window_start) | (verification_times > window_end)).any():
        raise ValueError("verification_time fora da janela congelada.")
    for name, path in [
        ("train", TRAIN_DATA_PATH),
        ("validation", VALIDATION_DATA_PATH),
        ("test", TEST_DATA_PATH),
        ("legitphish", EXTERNAL_DATA_PATH),
    ]:
        overlap = int(temporal_df["url"].isin(read_url_set(path)).sum())
        if overlap:
            raise ValueError(f"Dataset temporal possui overlap com {name}.")


def build_temporal_lexical_features(temporal_df: pd.DataFrame) -> pd.DataFrame:
    extractor = LexicalFeatureExtractor()
    features_df = extractor.transform(temporal_df["url"])
    validate_lexical_features(features_df, len(temporal_df))
    metadata_df = pd.DataFrame(
        {
            "row_id": range(len(temporal_df)),
            "url": temporal_df["url"].tolist(),
            "label": temporal_df["label"].astype(int).tolist(),
            "verification_time": temporal_df["verification_time"].tolist(),
        }
    )
    return pd.concat([metadata_df, features_df], axis=1)


def validate_lexical_features(features_df: pd.DataFrame, row_count: int) -> None:
    if features_df.columns.tolist() != LEXICAL_FEATURE_NAMES:
        raise ValueError("Features lexicais temporais fora da ordem oficial.")
    if features_df.shape != (row_count, 34):
        raise ValueError("Features lexicais temporais devem ter 34 colunas.")
    values = features_df.to_numpy(dtype=float)
    if np.isnan(values).any() or np.isinf(values).any():
        raise ValueError("Features lexicais temporais contem NaN ou infinito.")


def validate_vectorizer_configuration(vectorizer) -> dict[str, Any]:
    expected = {
        "analyzer": TFIDF_ANALYZER,
        "ngram_range": TFIDF_NGRAM_RANGE,
        "lowercase": TFIDF_LOWERCASE,
        "min_df": TFIDF_MIN_DF,
        "max_df": 1.0,
        "max_features": TFIDF_MAX_FEATURES,
        "sublinear_tf": TFIDF_SUBLINEAR_TF,
        "norm": TFIDF_NORM,
        "dtype": TFIDF_DTYPE,
    }
    found = {
        "analyzer": vectorizer.analyzer,
        "ngram_range": vectorizer.ngram_range,
        "lowercase": vectorizer.lowercase,
        "min_df": vectorizer.min_df,
        "max_df": vectorizer.max_df,
        "max_features": vectorizer.max_features,
        "sublinear_tf": vectorizer.sublinear_tf,
        "norm": vectorizer.norm,
        "dtype": vectorizer.dtype,
    }
    parameter_checks = {key: found[key] == expected[key] for key in expected}
    passed = all(parameter_checks.values())
    if not passed:
        raise ValueError("Configuracao do vectorizer temporal diverge da oficial.")
    return {
        "expected": _serializable_config(expected),
        "found": _serializable_config(found),
        "parameter_checks": parameter_checks,
        "passed": True,
    }


def validate_tfidf_matrix(
    matrix: sparse.spmatrix,
    row_count: int,
    vocabulary_size: int,
) -> None:
    if not sparse.issparse(matrix):
        raise ValueError("TF-IDF temporal deve ser esparso.")
    if matrix.shape != (row_count, vocabulary_size):
        raise ValueError(f"TF-IDF temporal shape inesperado: {matrix.shape}")
    if matrix.dtype != np.float32:
        raise ValueError(f"TF-IDF temporal dtype inesperado: {matrix.dtype}")
    data = matrix.data
    if np.isnan(data).any() or np.isinf(data).any():
        raise ValueError("TF-IDF temporal contem NaN ou infinito.")


def build_temporal_features_manifest(
    temporal_df: pd.DataFrame,
    recent_manifest: dict[str, Any],
    temporal_dataset_fingerprint: str,
    lexical_df: pd.DataFrame,
    X_temporal: sparse.spmatrix,
    vectorizer,
    vectorizer_validation: dict[str, Any],
    lexical_time: float,
    tfidf_time: float,
) -> dict[str, Any]:
    stats = sparse_matrix_stats(X_temporal)
    validation_errors: list[str] = []
    return {
        "source_dataset": str(PHISHTANK_TEMPORAL_RECENT_365D_PATH),
        "temporal_dataset_fingerprint": temporal_dataset_fingerprint,
        "expected_temporal_dataset_fingerprint": recent_manifest["processed_sha256"],
        "row_count": int(len(temporal_df)),
        "lexical_feature_count": len(LEXICAL_FEATURE_NAMES),
        "lexical_path": str(PHISHTANK_TEMPORAL_RECENT_LEXICAL_FEATURES_PATH),
        "lexical_fingerprint": artifact_sha256(PHISHTANK_TEMPORAL_RECENT_LEXICAL_FEATURES_PATH),
        "lexical_columns": lexical_df.columns.tolist(),
        "tfidf_path": str(PHISHTANK_TEMPORAL_RECENT_TFIDF_FEATURES_PATH),
        "tfidf_shape": stats["shape"],
        "tfidf_nnz": stats["nnz"],
        "tfidf_density": stats["density"],
        "tfidf_dtype": stats["dtype"],
        "tfidf_fingerprint": sparse_matrix_fingerprint(X_temporal),
        "vectorizer_path": str(TFIDF_VECTORIZER_PATH),
        "vectorizer_fingerprint": artifact_sha256(TFIDF_VECTORIZER_PATH),
        "vectorizer_configuration_valid": bool(vectorizer_validation["passed"]),
        "vectorizer_configuration_validation": vectorizer_validation,
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "vocabulary_fingerprint": vocabulary_fingerprint(vectorizer),
        "idf_fingerprint": idf_fingerprint(vectorizer),
        "lexical_transform_time_seconds": float(lexical_time),
        "tfidf_transform_time_seconds": float(tfidf_time),
        "validation_passed": not validation_errors,
        "validation_errors": validation_errors,
    }


def save_manifest(manifest: dict[str, Any]) -> None:
    TEMPORAL_FEATURES_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TEMPORAL_FEATURES_MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)


def validate_manifest(manifest: dict[str, Any]) -> None:
    if not manifest["validation_passed"]:
        raise ValueError("Manifest de features temporais invalido.")


def _serializable_config(config: dict[str, Any]) -> dict[str, Any]:
    output = {}
    for key, value in config.items():
        if key == "dtype":
            output[key] = "float32" if value == np.float32 else str(value)
        elif isinstance(value, tuple):
            output[key] = list(value)
        else:
            output[key] = value
    return output


if __name__ == "__main__":
    generate_temporal_features()
