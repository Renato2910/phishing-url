from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import parse_qsl, urlsplit

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


SUSPICIOUS_TERMS = ("login", "secure", "verify", "account", "update")

LEXICAL_FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "fragment_length",
    "tld_length",
    "hostname_label_count",
    "estimated_subdomain_count",
    "path_depth",
    "query_param_count",
    "dot_count",
    "hyphen_count",
    "hostname_hyphen_count",
    "digit_count",
    "special_char_count",
    "slash_count",
    "percent_encoded_count",
    "digit_ratio",
    "url_entropy",
    "max_consecutive_digits",
    "max_token_length",
    "has_https",
    "has_ip_host",
    "has_at_symbol",
    "has_explicit_port",
    "has_punycode",
    "has_non_ascii",
    "has_hyphen_in_hostname",
    "suspicious_term_count",
    "has_login_term",
    "has_secure_term",
    "has_verify_term",
    "has_account_term",
    "has_update_term",
]

BINARY_FEATURE_NAMES = [
    "has_https",
    "has_ip_host",
    "has_at_symbol",
    "has_explicit_port",
    "has_punycode",
    "has_non_ascii",
    "has_hyphen_in_hostname",
    "has_login_term",
    "has_secure_term",
    "has_verify_term",
    "has_account_term",
    "has_update_term",
]

FLOAT_FEATURE_NAMES = ["digit_ratio", "url_entropy"]

COUNT_FEATURE_NAMES = [
    name
    for name in LEXICAL_FEATURE_NAMES
    if name not in set(BINARY_FEATURE_NAMES + FLOAT_FEATURE_NAMES)
]


def extract_lexical_features(url: str) -> dict[str, int | float]:
    """
    Extract deterministic lexical features from a URL string.

    The original URL is only stripped. Full lowercasing is used only for
    case-insensitive checks such as suspicious terms and punycode detection.
    IP hostnames keep hostname_length, dot_count, digit_count and digit_ratio,
    but domain-derived features are set to zero: tld_length,
    hostname_label_count and estimated_subdomain_count.
    The estimated subdomain count is an approximation:
    max(hostname_label_count - 2, 0). It does not identify registered domains
    such as co.uk correctly.
    """
    clean_url = _validate_url_input(url)
    parsed_url = _safe_urlsplit(clean_url)
    hostname = parsed_url.hostname or ""
    has_ip_host = _is_ip_address(hostname)
    hostname_labels = [] if has_ip_host else [label for label in hostname.split(".") if label]

    url_length = len(clean_url)
    digit_count = sum(char.isdigit() for char in clean_url)
    lower_url = clean_url.lower()
    suspicious_flags = {
        term: int(term in lower_url)
        for term in SUSPICIOUS_TERMS
    }

    features = {
        "url_length": url_length,
        "hostname_length": len(hostname),
        "path_length": len(parsed_url.path),
        "query_length": len(parsed_url.query),
        "fragment_length": len(parsed_url.fragment),
        "tld_length": 0 if has_ip_host else len(hostname_labels[-1]) if hostname_labels else 0,
        "hostname_label_count": len(hostname_labels),
        "estimated_subdomain_count": max(len(hostname_labels) - 2, 0),
        "path_depth": _path_depth(parsed_url.path),
        "query_param_count": len(parse_qsl(parsed_url.query, keep_blank_values=True)),
        "dot_count": clean_url.count("."),
        "hyphen_count": clean_url.count("-"),
        "hostname_hyphen_count": hostname.count("-"),
        "digit_count": digit_count,
        "special_char_count": sum(not char.isalnum() for char in clean_url),
        "slash_count": clean_url.count("/"),
        "percent_encoded_count": len(re.findall(r"%[0-9A-Fa-f]{2}", clean_url)),
        "digit_ratio": digit_count / url_length if url_length else 0.0,
        "url_entropy": _shannon_entropy(clean_url),
        "max_consecutive_digits": _max_regex_match_length(r"\d+", clean_url),
        "max_token_length": _max_regex_match_length(r"[A-Za-z0-9]+", clean_url),
        "has_https": int(parsed_url.scheme == "https"),
        "has_ip_host": int(has_ip_host),
        "has_at_symbol": int("@" in clean_url),
        "has_explicit_port": int(_has_valid_explicit_port(parsed_url)),
        "has_punycode": int("xn--" in hostname.lower()),
        "has_non_ascii": int(any(ord(char) > 127 for char in clean_url)),
        "has_hyphen_in_hostname": int("-" in hostname),
        "suspicious_term_count": sum(suspicious_flags.values()),
        "has_login_term": suspicious_flags["login"],
        "has_secure_term": suspicious_flags["secure"],
        "has_verify_term": suspicious_flags["verify"],
        "has_account_term": suspicious_flags["account"],
        "has_update_term": suspicious_flags["update"],
    }

    return {name: features[name] for name in LEXICAL_FEATURE_NAMES}


class LexicalFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer for lexical URL features.

    The transformer is stateless: fit validates input and returns self.
    transform returns a pandas DataFrame with columns in LEXICAL_FEATURE_NAMES.
    """

    def fit(self, X, y=None):
        _as_url_list(X)
        return self

    def transform(self, X):
        urls = _as_url_list(X)
        rows = [extract_lexical_features(url) for url in urls]
        return pd.DataFrame(rows, columns=LEXICAL_FEATURE_NAMES)

    def get_feature_names_out(self, input_features=None):
        return np.array(LEXICAL_FEATURE_NAMES, dtype=object)


def _validate_url_input(url: str) -> str:
    if url is None:
        raise ValueError("URL ausente: valor None nao e permitido.")

    if not isinstance(url, str) and pd.isna(url):
        raise ValueError("URL ausente: NaN nao e permitido.")

    if not isinstance(url, str):
        raise ValueError("URL deve ser string.")

    clean_url = url.strip()
    if clean_url == "":
        raise ValueError("URL vazia apos strip().")

    return clean_url


def _safe_urlsplit(clean_url: str):
    if clean_url.startswith("//"):
        return urlsplit(clean_url)

    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", clean_url):
        return urlsplit(clean_url)

    return urlsplit("//" + clean_url)


def _path_depth(path: str) -> int:
    return len([segment for segment in path.split("/") if segment])


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0

    counts = Counter(value)
    length = len(value)
    return -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )


def _max_regex_match_length(pattern: str, value: str) -> int:
    matches = re.findall(pattern, value)
    if not matches:
        return 0
    return max(len(match) for match in matches)


def _is_ip_address(hostname: str) -> bool:
    if not hostname:
        return False

    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        return False

    return True


def _has_valid_explicit_port(parsed_url) -> bool:
    if not parsed_url.netloc:
        return False

    hostname = parsed_url.hostname
    if not hostname:
        return False

    netloc_without_auth = parsed_url.netloc.rsplit("@", maxsplit=1)[-1]
    has_port_marker = (
        netloc_without_auth.startswith("[") and "]:" in netloc_without_auth
    ) or (
        not netloc_without_auth.startswith("[") and ":" in netloc_without_auth
    )

    if not has_port_marker:
        return False

    try:
        parsed_url.port
    except ValueError:
        return False

    return parsed_url.port is not None


def _as_url_list(X) -> list[str]:
    if isinstance(X, str):
        raise ValueError("A entrada deve ser uma colecao de URLs, nao uma string isolada.")

    if isinstance(X, pd.Series):
        values = X.tolist()
    elif isinstance(X, np.ndarray):
        if X.ndim != 1:
            raise ValueError("A entrada deve ser unidimensional.")
        values = X.tolist()
    elif isinstance(X, (list, tuple)):
        values = list(X)
    else:
        try:
            values = list(X)
        except TypeError as exc:
            raise ValueError(
                "A entrada deve ser pandas.Series, lista ou array unidimensional."
            ) from exc

    for value in values:
        _validate_url_input(value)

    return values
