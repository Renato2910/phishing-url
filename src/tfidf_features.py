from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


TFIDF_ANALYZER = "char"
TFIDF_NGRAM_RANGE = (3, 5)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 1.0
TFIDF_MAX_FEATURES = 100000
TFIDF_SUBLINEAR_TF = True
TFIDF_NORM = "l2"
TFIDF_LOWERCASE = False
TFIDF_DTYPE = np.float32


def build_tfidf_vectorizer() -> TfidfVectorizer:
    """
    Builds the official initial TF-IDF configuration for this experiment.

    The vectorizer must be fitted only on train URLs. Other datasets must use
    transform with the fitted artifact.
    """
    return TfidfVectorizer(
        analyzer=TFIDF_ANALYZER,
        ngram_range=TFIDF_NGRAM_RANGE,
        lowercase=TFIDF_LOWERCASE,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        max_features=TFIDF_MAX_FEATURES,
        sublinear_tf=TFIDF_SUBLINEAR_TF,
        norm=TFIDF_NORM,
        dtype=TFIDF_DTYPE,
    )


def tfidf_configuration() -> dict[str, Any]:
    return {
        "analyzer": TFIDF_ANALYZER,
        "ngram_range": list(TFIDF_NGRAM_RANGE),
        "lowercase": TFIDF_LOWERCASE,
        "min_df": TFIDF_MIN_DF,
        "max_df": TFIDF_MAX_DF,
        "max_features": TFIDF_MAX_FEATURES,
        "sublinear_tf": TFIDF_SUBLINEAR_TF,
        "norm": TFIDF_NORM,
        "dtype": "float32",
    }


def validate_url_value(url, dataset_name: str = "urls", index=None) -> str:
    if url is None:
        raise ValueError(f"{dataset_name}[{index}] contem URL None.")

    if not isinstance(url, str) and pd.isna(url):
        raise ValueError(f"{dataset_name}[{index}] contem URL NaN.")

    if not isinstance(url, str):
        raise ValueError(f"{dataset_name}[{index}] deve ser string.")

    clean_url = url.strip()
    if clean_url == "":
        raise ValueError(f"{dataset_name}[{index}] contem URL vazia apos strip().")

    return clean_url


def validate_url_collection(urls, dataset_name: str = "urls") -> list[str]:
    if isinstance(urls, str):
        raise ValueError("A entrada deve ser uma colecao de URLs, nao uma string isolada.")

    if isinstance(urls, pd.Series):
        values = urls.tolist()
    elif isinstance(urls, np.ndarray):
        if urls.ndim != 1:
            raise ValueError(f"{dataset_name} deve ser unidimensional.")
        values = urls.tolist()
    elif isinstance(urls, (list, tuple)):
        values = list(urls)
    else:
        try:
            values = list(urls)
        except TypeError as exc:
            raise ValueError(
                "A entrada deve ser pandas.Series, lista, tupla ou array unidimensional."
            ) from exc

    return [
        validate_url_value(url, dataset_name=dataset_name, index=index)
        for index, url in enumerate(values)
    ]


def vocabulary_fingerprint(vectorizer: TfidfVectorizer) -> str:
    items = sorted(
        (ngram, int(index))
        for ngram, index in vectorizer.vocabulary_.items()
    )
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def idf_fingerprint(vectorizer: TfidfVectorizer) -> str:
    idf_values = np.asarray(vectorizer.idf_, dtype=np.float64)
    return hashlib.sha256(idf_values.tobytes()).hexdigest()


def sparse_matrix_fingerprint(matrix: sparse.spmatrix) -> str:
    csr_matrix = matrix.tocsr()
    digest = hashlib.sha256()
    digest.update(np.asarray(csr_matrix.shape, dtype=np.int64).tobytes())
    digest.update(csr_matrix.data.tobytes())
    digest.update(csr_matrix.indices.tobytes())
    digest.update(csr_matrix.indptr.tobytes())
    return digest.hexdigest()


def sparse_matrix_stats(matrix: sparse.spmatrix) -> dict[str, Any]:
    csr_matrix = matrix.tocsr()
    rows, columns = csr_matrix.shape
    denominator = rows * columns
    memory_bytes = (
        csr_matrix.data.nbytes
        + csr_matrix.indices.nbytes
        + csr_matrix.indptr.nbytes
    )
    return {
        "shape": [int(rows), int(columns)],
        "nnz": int(csr_matrix.nnz),
        "density": float(csr_matrix.nnz / denominator) if denominator else 0.0,
        "dtype": str(csr_matrix.dtype),
        "memory_usage_bytes": int(memory_bytes),
        "memory_usage_mb": round(memory_bytes / (1024 * 1024), 6),
    }


def idf_statistics(vectorizer: TfidfVectorizer) -> dict[str, float]:
    idf_values = np.asarray(vectorizer.idf_, dtype=np.float64)
    return {
        "min": float(idf_values.min()) if idf_values.size else 0.0,
        "max": float(idf_values.max()) if idf_values.size else 0.0,
        "mean": float(idf_values.mean()) if idf_values.size else 0.0,
        "median": float(np.median(idf_values)) if idf_values.size else 0.0,
    }


def zero_vector_summary(matrix: sparse.spmatrix) -> dict[str, Any]:
    csr_matrix = matrix.tocsr()
    row_nnz = np.diff(csr_matrix.indptr)
    zero_count = int((row_nnz == 0).sum())
    rows = csr_matrix.shape[0]
    return {
        "zero_vector_rows": zero_count,
        "zero_vector_percentage": round((zero_count / rows) * 100, 6) if rows else 0.0,
    }
