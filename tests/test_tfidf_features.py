from pathlib import Path
import sys
import uuid

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generate_tfidf_features import _urls_from_split
from src.tfidf_features import (
    TFIDF_ANALYZER,
    TFIDF_DTYPE,
    TFIDF_LOWERCASE,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_NORM,
    TFIDF_SUBLINEAR_TF,
    build_tfidf_vectorizer,
    validate_url_collection,
)
from src.validate_tfidf_features import compare_sparse_matrices


def test_tfidf_configuration():
    vectorizer = build_tfidf_vectorizer()

    assert vectorizer.analyzer == TFIDF_ANALYZER == "char"
    assert vectorizer.ngram_range == TFIDF_NGRAM_RANGE == (3, 5)
    assert vectorizer.lowercase is TFIDF_LOWERCASE is False
    assert vectorizer.min_df == TFIDF_MIN_DF == 2
    assert vectorizer.max_features == TFIDF_MAX_FEATURES == 100000
    assert vectorizer.sublinear_tf is TFIDF_SUBLINEAR_TF is True
    assert vectorizer.norm == TFIDF_NORM == "l2"
    assert vectorizer.dtype == TFIDF_DTYPE == np.float32


def test_character_ngrams_are_learned():
    vectorizer = build_tfidf_vectorizer()
    vectorizer.fit(["abcde", "abcde"])

    vocabulary = set(vectorizer.vocabulary_)
    assert "abc" in vocabulary
    assert "abcd" in vocabulary
    assert "abcde" in vocabulary
    assert "ab" not in vocabulary


def test_fit_transform_and_transform_have_same_number_of_columns():
    train_urls = [
        "https://example.com/login",
        "https://example.com/account",
        "http://test.com/verify",
    ]
    validation_urls = ["https://example.com/update"]
    vectorizer = build_tfidf_vectorizer()

    X_train = vectorizer.fit_transform(train_urls)
    X_validation = vectorizer.transform(validation_urls)

    assert X_validation.shape[1] == X_train.shape[1]


def test_vocabulary_and_idf_do_not_change_after_transform():
    train_urls = [
        "https://example.com/abcdef",
        "https://example.com/abcxyz",
    ]
    validation_urls = ["https://example.com/UNIQUEVALIDATIONTOKEN"]
    vectorizer = build_tfidf_vectorizer()
    vectorizer.fit(train_urls)
    vocabulary_before = dict(vectorizer.vocabulary_)
    idf_before = vectorizer.idf_.copy()

    vectorizer.transform(validation_urls)

    assert vectorizer.vocabulary_ == vocabulary_before
    assert np.array_equal(vectorizer.idf_, idf_before)


def test_determinism_for_same_training_data():
    train_urls = [
        "https://example.com/login",
        "https://example.com/account",
        "http://test.com/verify",
    ]
    vectorizer_a = build_tfidf_vectorizer()
    vectorizer_b = build_tfidf_vectorizer()

    matrix_a = vectorizer_a.fit_transform(train_urls)
    matrix_b = vectorizer_b.fit_transform(train_urls)

    assert vectorizer_a.vocabulary_ == vectorizer_b.vocabulary_
    assert np.array_equal(vectorizer_a.idf_, vectorizer_b.idf_)
    assert np.array_equal(matrix_a.tocsr().data, matrix_b.tocsr().data)
    assert np.array_equal(matrix_a.tocsr().indices, matrix_b.tocsr().indices)
    assert np.array_equal(matrix_a.tocsr().indptr, matrix_b.tocsr().indptr)


@pytest.mark.parametrize("url", [None, np.nan, "", "   "])
def test_invalid_url_values_raise_value_error(url):
    with pytest.raises(ValueError):
        validate_url_collection([url], dataset_name="test")


def test_generation_helper_uses_only_url_column():
    df = pd.DataFrame(
        {
            "url": [" https://example.com/login "],
            "label": ["LABEL_SHOULD_NOT_BE_USED"],
            "source": ["SOURCE_SHOULD_NOT_BE_USED"],
            "collected_at": ["DATE_SHOULD_NOT_BE_USED"],
        }
    )

    assert _urls_from_split(df, "synthetic") == ["https://example.com/login"]


def test_vectorizer_persistence_round_trip():
    train_urls = [
        "https://example.com/login",
        "https://example.com/account",
        "http://test.com/verify",
    ]
    validation_urls = ["https://example.com/verify"]
    vectorizer = build_tfidf_vectorizer()
    original_matrix = vectorizer.fit_transform(train_urls)
    original_validation = vectorizer.transform(validation_urls)
    temp_dir = PROJECT_ROOT / "tests" / "_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    path = temp_dir / f"tfidf_{uuid.uuid4().hex}.joblib"

    try:
        joblib.dump(vectorizer, path)
        loaded_vectorizer = joblib.load(path)
        loaded_validation = loaded_vectorizer.transform(validation_urls)

        assert loaded_vectorizer.vocabulary_ == vectorizer.vocabulary_
        assert np.array_equal(loaded_vectorizer.idf_, vectorizer.idf_)
        assert original_matrix.shape[1] == loaded_validation.shape[1]
        assert np.allclose(original_validation.toarray(), loaded_validation.toarray())
    finally:
        if path.exists():
            path.unlink()


def test_sparse_matrix_alignment_comparison_detects_exact_match():
    train_urls = [
        "https://example.com/login",
        "https://example.com/account",
        "http://test.com/verify",
    ]
    validation_urls = ["https://example.com/verify"]
    vectorizer = build_tfidf_vectorizer()
    vectorizer.fit(train_urls)

    saved_validation = vectorizer.transform(validation_urls).tocsr()
    recomputed_validation = vectorizer.transform(validation_urls).tocsr()
    comparison = compare_sparse_matrices(saved_validation, recomputed_validation)

    assert comparison["shape_matches"] is True
    assert comparison["indices_match"] is True
    assert comparison["indptr_match"] is True
    assert comparison["values_match"] is True
    assert comparison["fingerprint_matches"] is True
    assert comparison["passed"] is True


def test_sparse_matrix_alignment_comparison_detects_divergence():
    train_urls = [
        "https://example.com/login",
        "https://example.com/account",
        "http://test.com/verify",
    ]
    validation_urls = ["https://example.com/verify"]
    vectorizer = build_tfidf_vectorizer()
    vectorizer.fit(train_urls)

    expected_validation = vectorizer.transform(validation_urls).tocsr()
    altered_validation = expected_validation.copy()
    if altered_validation.nnz:
        altered_validation.data[0] = altered_validation.data[0] + np.float32(0.01)
    else:
        altered_validation = sparse.csr_matrix(
            ([np.float32(1.0)], ([0], [0])),
            shape=expected_validation.shape,
            dtype=np.float32,
        )

    comparison = compare_sparse_matrices(altered_validation, expected_validation)

    assert comparison["shape_matches"] is True
    assert comparison["values_match"] is False
    assert comparison["fingerprint_matches"] is False
    assert comparison["passed"] is False
