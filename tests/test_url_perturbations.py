from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.url_perturbations import (
    PERTURBATION_TYPES,
    dataset_fingerprint,
    generate_phishing_perturbations,
    network_key,
    perturb_url,
)


def _test_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "url": [
                "https://Example.com/login?x=1",
                "http://secure.example.com/path",
                "https://example.com:443/login",
                "https://example.com/path#frag",
                "https://legit.example/",
            ],
            "label": [1, 1, 1, 1, 0],
            "source": ["phreshphish"] * 5,
            "collected_at": ["2026-01-01"] * 5,
        }
    )


def test_perturbation_generation_is_deterministic():
    first_df, first_manifest = generate_phishing_perturbations(_test_df())
    second_df, second_manifest = generate_phishing_perturbations(_test_df())

    assert first_df.equals(second_df)
    assert first_manifest == second_manifest
    assert dataset_fingerprint(first_df) == dataset_fingerprint(second_df)


def test_network_key_original_equals_perturbed_for_all_valid_variants():
    robust_df, _manifest = generate_phishing_perturbations(_test_df())

    for row in robust_df.itertuples(index=False):
        assert network_key(row.original_url) == network_key(row.perturbed_url)


def test_scheme_case_does_not_change_logical_scheme():
    attempt = perturb_url("https://example.com/login", "scheme_case")

    assert attempt.equivalence_passed is True
    assert attempt.perturbed_url.startswith("HTTPS://")
    assert network_key(attempt.perturbed_url)[0] == "https"


def test_hostname_case_does_not_change_logical_hostname():
    attempt = perturb_url("https://example.com/login", "hostname_case")

    assert attempt.equivalence_passed is True
    assert attempt.perturbed_url != "https://example.com/login"
    assert network_key(attempt.perturbed_url)[1] == "example.com"


def test_default_port_explicit_keeps_effective_port():
    add_attempt = perturb_url("https://example.com/login", "default_port_explicit")
    remove_attempt = perturb_url("https://example.com:443/login", "default_port_explicit")

    assert add_attempt.equivalence_passed is True
    assert ":443" in add_attempt.perturbed_url
    assert network_key(add_attempt.perturbed_url)[2] == 443
    assert remove_attempt.equivalence_passed is True
    assert ":443" not in remove_attempt.perturbed_url
    assert network_key(remove_attempt.perturbed_url)[2] == 443


def test_empty_fragment_does_not_change_network_key():
    attempt = perturb_url("https://example.com/login?x=1", "empty_fragment")

    assert attempt.equivalence_passed is True
    assert attempt.perturbed_url.endswith("#")
    assert network_key("https://example.com/login?x=1") == network_key(
        attempt.perturbed_url
    )


def test_composed_safe_keeps_equivalence():
    attempt = perturb_url("https://example.com/login?x=1", "composed_safe")

    assert attempt.equivalence_passed is True
    assert network_key("https://example.com/login?x=1") == network_key(
        attempt.perturbed_url
    )


def test_invalid_transformation_is_discarded():
    attempt = perturb_url("https://example.com:444/login", "default_port_explicit")

    assert attempt.equivalence_passed is False
    assert attempt.perturbed_url is None
    assert attempt.skip_reason == "non_default_port"


def test_no_identical_variant_is_persisted():
    robust_df, _manifest = generate_phishing_perturbations(_test_df())

    assert not (robust_df["original_url"] == robust_df["perturbed_url"]).any()


def test_no_labels_different_from_one_are_persisted():
    robust_df, _manifest = generate_phishing_perturbations(_test_df())

    assert set(robust_df["label"].unique()) == {1}
    assert 4 not in robust_df["original_row_id"].tolist()


def test_all_perturbation_types_are_known():
    assert PERTURBATION_TYPES == [
        "scheme_case",
        "hostname_case",
        "default_port_explicit",
        "empty_fragment",
        "composed_safe",
    ]
