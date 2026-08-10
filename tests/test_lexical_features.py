from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lexical_features import (
    LEXICAL_FEATURE_NAMES,
    LexicalFeatureExtractor,
    extract_lexical_features,
)


def test_common_https_url_features():
    features = extract_lexical_features("https://example.com/login?user=123")

    assert features["has_https"] == 1
    assert features["has_login_term"] == 1
    assert features["query_param_count"] == 1
    assert features["digit_count"] == 3
    assert features["hostname_length"] == len("example.com")
    assert features["hostname_label_count"] == 2


def test_ip_url_features():
    features = extract_lexical_features("http://192.168.0.1/verify")

    assert features["has_ip_host"] == 1
    assert features["has_verify_term"] == 1


def test_punycode_url_features():
    features = extract_lexical_features("https://xn--exmple-cua.com/account")

    assert features["has_punycode"] == 1
    assert features["has_account_term"] == 1


def test_url_without_scheme_parses_hostname():
    features = extract_lexical_features("example.com/update/profile")

    assert features["hostname_length"] == len("example.com")
    assert features["hostname_label_count"] == 2
    assert features["has_update_term"] == 1
    assert features["path_depth"] == 2


def test_url_with_valid_port():
    features = extract_lexical_features("http://example.com:8080/secure")

    assert features["has_explicit_port"] == 1
    assert features["has_secure_term"] == 1


def test_url_without_scheme_with_port_parses_hostname_and_port():
    features = extract_lexical_features("example.com:8080/secure")

    assert features["hostname_length"] == 11
    assert features["hostname_label_count"] == 2
    assert features["has_explicit_port"] == 1
    assert features["has_secure_term"] == 1


def test_localhost_without_scheme_with_port():
    features = extract_lexical_features("localhost:8080/path")

    assert features["hostname_length"] == len("localhost")
    assert features["hostname_label_count"] == 1
    assert features["has_explicit_port"] == 1
    assert features["path_depth"] == 1


def test_ip_without_scheme_with_port():
    features = extract_lexical_features("192.168.0.1:8080/login")

    assert features["has_ip_host"] == 1
    assert features["has_explicit_port"] == 1
    assert features["has_login_term"] == 1


def test_percent_encoded_count():
    features = extract_lexical_features("https://example.com/%6Cogin")

    assert features["percent_encoded_count"] == 1
    assert features["has_login_term"] == 0


def test_ip_domain_features_are_zeroed():
    features = extract_lexical_features("http://192.168.0.1/verify")

    assert features["has_ip_host"] == 1
    assert features["tld_length"] == 0
    assert features["hostname_label_count"] == 0
    assert features["estimated_subdomain_count"] == 0


@pytest.mark.parametrize("url", [None, "", "   ", 123, 12.5, True])
def test_invalid_inputs_raise_value_error(url):
    with pytest.raises(ValueError):
        extract_lexical_features(url)


def test_determinism_for_same_url():
    url = "https://example.com/login?user=123"

    assert extract_lexical_features(url) == extract_lexical_features(url)


def test_feature_schema_order():
    features = extract_lexical_features("https://example.com/login?user=123")

    assert list(features.keys()) == LEXICAL_FEATURE_NAMES


def test_sklearn_transformer_returns_named_dataframe():
    transformer = LexicalFeatureExtractor()

    result = transformer.fit(["https://example.com/login"]).transform(
        ["https://example.com/login"]
    )

    assert result.columns.tolist() == LEXICAL_FEATURE_NAMES
    assert transformer.get_feature_names_out().tolist() == LEXICAL_FEATURE_NAMES


def test_sklearn_transformer_rejects_single_string():
    with pytest.raises(ValueError):
        LexicalFeatureExtractor().transform("https://example.com")
