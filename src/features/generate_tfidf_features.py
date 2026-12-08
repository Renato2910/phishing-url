from __future__ import annotations

import json

import joblib
import pandas as pd
from scipy import sparse

from src.config import (
    EXTERNAL_DATA_PATH,
    EXTERNAL_TFIDF_FEATURES_PATH,
    TEMPORAL_DATA_PATH,
    TEMPORAL_TFIDF_FEATURES_PATH,
    TEST_DATA_PATH,
    TEST_TFIDF_FEATURES_PATH,
    TFIDF_FEATURES_DATA_DIR,
    TFIDF_VALIDATION_REPORT_PATH,
    TFIDF_VECTORIZER_PATH,
    TRAIN_DATA_PATH,
    TRAIN_TFIDF_FEATURES_PATH,
    VALIDATION_DATA_PATH,
    VALIDATION_TFIDF_FEATURES_PATH,
    VECTORIZERS_DIR,
)
from src.features.generate_lexical_features import METADATA_COLUMNS
from src.features.tfidf_features import (
    build_tfidf_vectorizer,
    idf_fingerprint,
    idf_statistics,
    sparse_matrix_fingerprint,
    sparse_matrix_stats,
    tfidf_configuration,
    validate_url_collection,
    vocabulary_fingerprint,
    zero_vector_summary,
)


SPLIT_PATHS = {
    "train": TRAIN_DATA_PATH,
    "validation": VALIDATION_DATA_PATH,
    "test": TEST_DATA_PATH,
    "external_legitphish": EXTERNAL_DATA_PATH,
    "temporal_phishtank": TEMPORAL_DATA_PATH,
}

TFIDF_MATRIX_PATHS = {
    "train": TRAIN_TFIDF_FEATURES_PATH,
    "validation": VALIDATION_TFIDF_FEATURES_PATH,
    "test": TEST_TFIDF_FEATURES_PATH,
    "external_legitphish": EXTERNAL_TFIDF_FEATURES_PATH,
    "temporal_phishtank": TEMPORAL_TFIDF_FEATURES_PATH,
}


def generate_tfidf_features() -> None:
    """
    Generates sparse TF-IDF matrices.

    Methodological rule:
    - fit_transform is used exclusively on train URLs.
    - transform is used on validation, test, external and temporal URLs.
    """
    split_dfs = {
        dataset_name: _read_split(dataset_name, split_path)
        for dataset_name, split_path in SPLIT_PATHS.items()
    }

    train_urls = _urls_from_split(split_dfs["train"], "train")
    validation_urls = _urls_from_split(split_dfs["validation"], "validation")
    test_urls = _urls_from_split(split_dfs["test"], "test")
    external_urls = _urls_from_split(split_dfs["external_legitphish"], "external_legitphish")
    temporal_urls = _urls_from_split(split_dfs["temporal_phishtank"], "temporal_phishtank")

    vectorizer = build_tfidf_vectorizer()

    X_train = vectorizer.fit_transform(train_urls)
    X_validation = vectorizer.transform(validation_urls)
    X_test = vectorizer.transform(test_urls)
    X_external = vectorizer.transform(external_urls)
    X_temporal = vectorizer.transform(temporal_urls)

    matrices = {
        "train": X_train,
        "validation": X_validation,
        "test": X_test,
        "external_legitphish": X_external,
        "temporal_phishtank": X_temporal,
    }

    TFIDF_FEATURES_DATA_DIR.mkdir(parents=True, exist_ok=True)
    VECTORIZERS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(vectorizer, TFIDF_VECTORIZER_PATH)
    for dataset_name, matrix in matrices.items():
        sparse.save_npz(TFIDF_MATRIX_PATHS[dataset_name], matrix.tocsr())

    report = _build_generation_report(vectorizer, matrices, split_dfs)
    _save_report(report)

    print(f"Vectorizer salvo em: {TFIDF_VECTORIZER_PATH}")
    for dataset_name, matrix in matrices.items():
        print(
            f"{dataset_name}: shape={matrix.shape} nnz={matrix.nnz} "
            f"salvo em {TFIDF_MATRIX_PATHS[dataset_name]}"
        )
    print(f"Metadados salvos em: {TFIDF_VALIDATION_REPORT_PATH}")


def _read_split(dataset_name: str, split_path) -> pd.DataFrame:
    if not split_path.exists():
        raise FileNotFoundError(f"Split ausente para {dataset_name}: {split_path}")

    df = pd.read_csv(split_path)
    missing_columns = set(METADATA_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"{dataset_name} nao contem colunas obrigatorias: {sorted(missing_columns)}"
        )

    return df


def _urls_from_split(df: pd.DataFrame, dataset_name: str) -> list[str]:
    return validate_url_collection(df["url"], dataset_name=dataset_name)


def _build_generation_report(vectorizer, matrices: dict, split_dfs: dict) -> dict:
    matrix_shapes = {
        name: sparse_matrix_stats(matrix)["shape"]
        for name, matrix in matrices.items()
    }
    matrix_stats = {
        name: sparse_matrix_stats(matrix)
        for name, matrix in matrices.items()
    }
    return {
        "configuration": tfidf_configuration(),
        "fit_dataset": "train",
        "fit_rows": int(len(split_dfs["train"])),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "matrix_shapes": matrix_shapes,
        "non_zero_elements": {
            name: matrix_stats[name]["nnz"]
            for name in matrices
        },
        "density": {
            name: matrix_stats[name]["density"]
            for name in matrices
        },
        "memory_usage": {
            name: {
                "bytes": matrix_stats[name]["memory_usage_bytes"],
                "mb": matrix_stats[name]["memory_usage_mb"],
            }
            for name in matrices
        },
        "idf_statistics": idf_statistics(vectorizer),
        "vocabulary_fingerprint": vocabulary_fingerprint(vectorizer),
        "idf_fingerprint": idf_fingerprint(vectorizer),
        "matrix_fingerprints": {
            name: sparse_matrix_fingerprint(matrix)
            for name, matrix in matrices.items()
        },
        "zero_vectors": {
            name: zero_vector_summary(matrix)
            for name, matrix in matrices.items()
            if name != "train"
        },
        "fit_integrity": {
            "fit_dataset": "train",
            "expected_train_rows": int(len(split_dfs["train"])),
            "fit_rows": int(matrices["train"].shape[0]),
            "vocabulary_derived_from_train_only": True,
        },
        "validation_errors": [],
        "generation_completed": True,
        "validation_status": "pending",
        "validation_passed": False,
    }


def _save_report(report: dict) -> None:
    TFIDF_VALIDATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TFIDF_VALIDATION_REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    generate_tfidf_features()
