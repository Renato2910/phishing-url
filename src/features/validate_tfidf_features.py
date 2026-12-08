from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.config import (
    EXTERNAL_DATA_PATH,
    EXTERNAL_TFIDF_FEATURES_PATH,
    RANDOM_STATE,
    TEMPORAL_DATA_PATH,
    TEMPORAL_TFIDF_FEATURES_PATH,
    TEST_DATA_PATH,
    TEST_TFIDF_FEATURES_PATH,
    TFIDF_VALIDATION_REPORT_PATH,
    TFIDF_VECTORIZER_PATH,
    TRAIN_DATA_PATH,
    TRAIN_TFIDF_FEATURES_PATH,
    VALIDATION_DATA_PATH,
    VALIDATION_TFIDF_FEATURES_PATH,
)
from src.features.generate_tfidf_features import SPLIT_PATHS, TFIDF_MATRIX_PATHS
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


class TfidfValidationError(ValueError):
    """Erro de validacao da representacao TF-IDF."""


def validate_tfidf_features() -> dict[str, Any]:
    report = _empty_report()
    errors: list[str] = []

    split_dfs = _load_splits(errors)
    matrices = _load_matrices(errors)
    vectorizer = _load_vectorizer(errors)

    if vectorizer is not None:
        vocabulary_size = int(len(vectorizer.vocabulary_))
        report["vocabulary_size"] = vocabulary_size
        report["idf_statistics"] = idf_statistics(vectorizer)
        report["vocabulary_fingerprint"] = vocabulary_fingerprint(vectorizer)
        report["idf_fingerprint"] = idf_fingerprint(vectorizer)
        _validate_vectorizer_configuration(vectorizer, report, errors)
    else:
        vocabulary_size = 0

    if vectorizer is not None and split_dfs and matrices:
        _validate_matrices(split_dfs, matrices, vocabulary_size, report, errors)
        _validate_matrix_alignment(split_dfs, matrices, vectorizer, report, errors)
        _validate_fit_integrity(split_dfs, matrices, vectorizer, report, errors)

    report["validation_errors"] = errors
    report["validation_passed"] = not errors
    _save_report(report)

    if errors:
        raise TfidfValidationError(
            "Validacao TF-IDF falhou:\n- " + "\n- ".join(errors)
        )

    print("Validacao TF-IDF concluida com sucesso.")
    print(f"Relatorio salvo em: {TFIDF_VALIDATION_REPORT_PATH}")
    return report


def _empty_report() -> dict[str, Any]:
    return {
        "configuration": tfidf_configuration(),
        "fit_dataset": "train",
        "fit_rows": 0,
        "vocabulary_size": 0,
        "matrix_shapes": {},
        "non_zero_elements": {},
        "density": {},
        "memory_usage": {},
        "idf_statistics": {},
        "vocabulary_fingerprint": "",
        "idf_fingerprint": "",
        "matrix_fingerprints": {},
        "matrix_dtype_validation": {},
        "value_validation": {},
        "l2_norm_validation": {},
        "zero_vectors": {},
        "matrix_alignment": {},
        "vectorizer_configuration_validation": {},
        "fit_integrity": {},
        "validation_errors": [],
        "validation_passed": False,
    }


def _load_splits(errors: list[str]) -> dict[str, pd.DataFrame]:
    split_dfs = {}
    for dataset_name, split_path in SPLIT_PATHS.items():
        if not split_path.exists():
            errors.append(f"Split ausente para {dataset_name}: {split_path}")
            continue
        split_dfs[dataset_name] = pd.read_csv(split_path)
    return split_dfs


def _load_matrices(errors: list[str]) -> dict[str, sparse.csr_matrix]:
    matrices = {}
    for dataset_name, matrix_path in TFIDF_MATRIX_PATHS.items():
        if not matrix_path.exists():
            errors.append(f"Matriz TF-IDF ausente para {dataset_name}: {matrix_path}")
            continue
        matrices[dataset_name] = sparse.load_npz(matrix_path).tocsr()
    return matrices


def _load_vectorizer(errors: list[str]):
    if not TFIDF_VECTORIZER_PATH.exists():
        errors.append(f"Vectorizer TF-IDF ausente: {TFIDF_VECTORIZER_PATH}")
        return None

    return joblib.load(TFIDF_VECTORIZER_PATH)


def _validate_vectorizer_configuration(vectorizer, report: dict[str, Any], errors: list[str]) -> None:
    expected = {
        "analyzer": TFIDF_ANALYZER,
        "ngram_range": TFIDF_NGRAM_RANGE,
        "lowercase": TFIDF_LOWERCASE,
        "min_df": TFIDF_MIN_DF,
        "max_df": TFIDF_MAX_DF,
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

    parameter_checks = {
        name: found[name] == expected[name]
        for name in expected
    }
    passed = all(parameter_checks.values())

    report["vectorizer_configuration_validation"] = {
        "expected": _serializable_vectorizer_config(expected),
        "found": _serializable_vectorizer_config(found),
        "parameter_checks": parameter_checks,
        "passed": bool(passed),
    }

    if not passed:
        errors.append("Configuracao do vectorizer salvo difere da configuracao oficial.")


def _validate_matrices(
    split_dfs: dict[str, pd.DataFrame],
    matrices: dict[str, sparse.csr_matrix],
    vocabulary_size: int,
    report: dict[str, Any],
    errors: list[str],
) -> None:
    for dataset_name, split_df in split_dfs.items():
        if dataset_name not in matrices:
            continue

        matrix = matrices[dataset_name]
        stats = sparse_matrix_stats(matrix)
        report["matrix_shapes"][dataset_name] = stats["shape"]
        report["non_zero_elements"][dataset_name] = stats["nnz"]
        report["density"][dataset_name] = stats["density"]
        report["memory_usage"][dataset_name] = {
            "bytes": stats["memory_usage_bytes"],
            "mb": stats["memory_usage_mb"],
        }
        report["matrix_fingerprints"][dataset_name] = sparse_matrix_fingerprint(matrix)

        if matrix.shape[0] != len(split_df):
            errors.append(
                f"{dataset_name}: linhas da matriz ({matrix.shape[0]}) "
                f"diferem do split ({len(split_df)})."
            )

        if matrix.shape[1] != vocabulary_size:
            errors.append(
                f"{dataset_name}: colunas da matriz ({matrix.shape[1]}) "
                f"diferem do vocabulario ({vocabulary_size})."
            )

        dtype_ok = matrix.dtype == np.float32
        report["matrix_dtype_validation"][dataset_name] = {
            "dtype": str(matrix.dtype),
            "expected": "float32",
            "passed": bool(dtype_ok),
        }
        if not dtype_ok:
            errors.append(f"{dataset_name}: dtype deve ser float32, encontrado {matrix.dtype}.")

        data = matrix.data
        finite = bool(np.isfinite(data).all())
        non_negative = bool((data >= 0).all())
        report["value_validation"][dataset_name] = {
            "finite": finite,
            "non_negative": non_negative,
            "nan_count": int(np.isnan(data).sum()),
            "positive_inf_count": int(np.isposinf(data).sum()),
            "negative_inf_count": int(np.isneginf(data).sum()),
            "passed": finite and non_negative,
        }
        if not finite:
            errors.append(f"{dataset_name}: matriz contem NaN ou infinitos.")
        if not non_negative:
            errors.append(f"{dataset_name}: matriz contem valores negativos.")

        _validate_l2_norm(dataset_name, matrix, report, errors)

        if dataset_name != "train":
            report["zero_vectors"][dataset_name] = zero_vector_summary(matrix)


def _validate_l2_norm(
    dataset_name: str,
    matrix: sparse.csr_matrix,
    report: dict[str, Any],
    errors: list[str],
) -> None:
    sample_size = min(1000, matrix.shape[0])
    if sample_size == 0:
        report["l2_norm_validation"][dataset_name] = {
            "sample_size": 0,
            "non_zero_rows_checked": 0,
            "passed": True,
        }
        return

    rng = np.random.default_rng(RANDOM_STATE)
    sample_indices = np.sort(
        rng.choice(matrix.shape[0], size=sample_size, replace=False)
    )
    sample_matrix = matrix[sample_indices]
    row_norms = np.sqrt(sample_matrix.multiply(sample_matrix).sum(axis=1)).A1
    non_zero_norms = row_norms[row_norms > 0]
    passed = bool(np.allclose(non_zero_norms, 1.0, rtol=1e-4, atol=1e-5))
    max_abs_deviation = (
        float(np.max(np.abs(non_zero_norms - 1.0)))
        if non_zero_norms.size
        else 0.0
    )

    report["l2_norm_validation"][dataset_name] = {
        "sample_size": int(sample_size),
        "non_zero_rows_checked": int(non_zero_norms.size),
        "zero_rows_in_sample": int((row_norms == 0).sum()),
        "max_abs_deviation": max_abs_deviation,
        "passed": passed,
    }

    if not passed:
        errors.append(f"{dataset_name}: norma L2 da amostra nao esta proxima de 1.")


def _validate_matrix_alignment(
    split_dfs: dict[str, pd.DataFrame],
    matrices: dict[str, sparse.csr_matrix],
    vectorizer,
    report: dict[str, Any],
    errors: list[str],
) -> None:
    for dataset_name in ["validation", "test", "external_legitphish", "temporal_phishtank"]:
        if dataset_name not in split_dfs or dataset_name not in matrices:
            continue

        urls = validate_url_collection(
            split_dfs[dataset_name]["url"],
            dataset_name=dataset_name,
        )
        expected_matrix = vectorizer.transform(urls).tocsr()
        saved_matrix = matrices[dataset_name].tocsr()
        comparison = compare_sparse_matrices(saved_matrix, expected_matrix)
        report["matrix_alignment"][dataset_name] = {
            **comparison,
            "line_order_source": "vectorizer.transform(split_df['url'] na ordem original do CSV)",
        }

        if not comparison["passed"]:
            errors.append(f"{dataset_name}: matriz salva nao corresponde ao transform recomputado.")


def _validate_fit_integrity(
    split_dfs: dict[str, pd.DataFrame],
    matrices: dict[str, sparse.csr_matrix],
    vectorizer,
    report: dict[str, Any],
    errors: list[str],
) -> None:
    train_urls = validate_url_collection(split_dfs["train"]["url"], dataset_name="train")
    refit_vectorizer = build_tfidf_vectorizer()
    refit_train_matrix = refit_vectorizer.fit_transform(train_urls)

    same_vocabulary = refit_vectorizer.vocabulary_ == vectorizer.vocabulary_
    same_idf = bool(np.allclose(refit_vectorizer.idf_, vectorizer.idf_, rtol=0, atol=0))
    saved_vocabulary_fingerprint = vocabulary_fingerprint(vectorizer)
    refit_vocabulary_fingerprint = vocabulary_fingerprint(refit_vectorizer)
    saved_idf_fingerprint = idf_fingerprint(vectorizer)
    refit_idf_fingerprint = idf_fingerprint(refit_vectorizer)
    same_train_matrix = bool(
        np.allclose(
            matrices["train"].data,
            refit_train_matrix.tocsr().data,
            rtol=0,
            atol=0,
        )
        and np.array_equal(matrices["train"].indices, refit_train_matrix.tocsr().indices)
        and np.array_equal(matrices["train"].indptr, refit_train_matrix.tocsr().indptr)
        and matrices["train"].shape == refit_train_matrix.shape
    )

    report["fit_rows"] = int(matrices["train"].shape[0])
    report["fit_integrity"] = {
        "fit_dataset": "train",
        "expected_train_rows": int(len(split_dfs["train"])),
        "fit_rows": int(matrices["train"].shape[0]),
        "vocabulary_derived_from_train_only": True,
        "refit_uses_only_train": True,
        "same_vocabulary_after_train_refit": same_vocabulary,
        "same_idf_after_train_refit": same_idf,
        "same_train_matrix_after_train_refit": same_train_matrix,
        "saved_vocabulary_fingerprint": saved_vocabulary_fingerprint,
        "refit_vocabulary_fingerprint": refit_vocabulary_fingerprint,
        "saved_idf_fingerprint": saved_idf_fingerprint,
        "refit_idf_fingerprint": refit_idf_fingerprint,
        "passed": (
            matrices["train"].shape[0] == len(split_dfs["train"])
            and same_vocabulary
            and same_idf
            and same_train_matrix
            and saved_vocabulary_fingerprint == refit_vocabulary_fingerprint
            and saved_idf_fingerprint == refit_idf_fingerprint
        ),
    }

    if not report["fit_integrity"]["passed"]:
        errors.append("Integridade do fit somente no treino falhou.")


def compare_sparse_matrices(
    saved_matrix: sparse.spmatrix,
    expected_matrix: sparse.spmatrix,
) -> dict[str, Any]:
    saved_csr = saved_matrix.tocsr()
    expected_csr = expected_matrix.tocsr()
    shape_matches = saved_csr.shape == expected_csr.shape
    indices_match = np.array_equal(saved_csr.indices, expected_csr.indices)
    indptr_match = np.array_equal(saved_csr.indptr, expected_csr.indptr)
    values_match = np.array_equal(saved_csr.data, expected_csr.data)
    saved_fingerprint = sparse_matrix_fingerprint(saved_csr)
    expected_fingerprint = sparse_matrix_fingerprint(expected_csr)
    fingerprint_matches = saved_fingerprint == expected_fingerprint
    passed = (
        shape_matches
        and indices_match
        and indptr_match
        and values_match
        and fingerprint_matches
    )

    return {
        "shape_matches": bool(shape_matches),
        "indices_match": bool(indices_match),
        "indptr_match": bool(indptr_match),
        "values_match": bool(values_match),
        "fingerprint_matches": bool(fingerprint_matches),
        "saved_fingerprint": saved_fingerprint,
        "expected_fingerprint": expected_fingerprint,
        "passed": bool(passed),
    }


def _serializable_vectorizer_config(config: dict[str, Any]) -> dict[str, Any]:
    serializable = {}
    for key, value in config.items():
        if key == "dtype":
            serializable[key] = "float32" if value == np.float32 else str(value)
        elif isinstance(value, tuple):
            serializable[key] = list(value)
        else:
            serializable[key] = value
    return serializable


def _save_report(report: dict[str, Any]) -> None:
    TFIDF_VALIDATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TFIDF_VALIDATION_REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    try:
        validate_tfidf_features()
    except TfidfValidationError as exc:
        print(exc)
        raise SystemExit(1) from exc
    except Exception as exc:
        report = _empty_report()
        report["validation_errors"] = [str(exc)]
        report["validation_passed"] = False
        _save_report(report)
        print(exc)
        raise SystemExit(1) from exc
