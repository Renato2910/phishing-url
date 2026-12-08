from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import SplitResult, urlsplit, urlunsplit

import pandas as pd


PERTURBATION_TYPES = [
    "scheme_case",
    "hostname_case",
    "default_port_explicit",
    "empty_fragment",
    "composed_safe",
]

GENERATION_VERSION = "url_robustness_v1"


@dataclass(frozen=True)
class PerturbationAttempt:
    perturbation_type: str
    perturbed_url: str | None
    equivalence_passed: bool
    skip_reason: str
    original_network_key: tuple[Any, ...] | None
    perturbed_network_key: tuple[Any, ...] | None


def network_key(url: str) -> tuple[str, str, int | None, str, str]:
    parsed = _parse_url_for_perturbation(url)
    scheme = parsed.scheme.lower()
    hostname = parsed.hostname.lower() if parsed.hostname else ""
    effective_port = _effective_port(parsed)
    return (scheme, hostname, effective_port, parsed.path, parsed.query)


def generate_phishing_perturbations(test_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    phishing_df = test_df[test_df["label"].astype(int) == 1].copy()
    rows: list[dict[str, Any]] = []
    skipped_counts = {perturbation_type: 0 for perturbation_type in PERTURBATION_TYPES}
    skipped_reason_counts: dict[str, int] = {}
    perturbation_counts = {perturbation_type: 0 for perturbation_type in PERTURBATION_TYPES}

    for original_row_id, source_row in phishing_df.iterrows():
        original_url = str(source_row["url"])
        seen_for_source: set[tuple[str, str]] = set()
        for perturbation_type in PERTURBATION_TYPES:
            attempt = perturb_url(original_url, perturbation_type)
            if not attempt.equivalence_passed or attempt.perturbed_url is None:
                skipped_counts[perturbation_type] += 1
                skipped_reason_counts[attempt.skip_reason] = (
                    skipped_reason_counts.get(attempt.skip_reason, 0) + 1
                )
                continue
            if attempt.perturbed_url == original_url:
                skipped_counts[perturbation_type] += 1
                skipped_reason_counts["identical_to_original"] = (
                    skipped_reason_counts.get("identical_to_original", 0) + 1
                )
                continue
            duplicate_key = attempt.perturbed_url
            if duplicate_key in seen_for_source:
                skipped_counts[perturbation_type] += 1
                skipped_reason_counts["duplicate_variant_for_source_url"] = (
                    skipped_reason_counts.get("duplicate_variant_for_source_url", 0) + 1
                )
                continue
            seen_for_source.add(duplicate_key)
            perturbation_counts[perturbation_type] += 1
            rows.append(
                {
                    "original_row_id": int(original_row_id),
                    "perturbation_id": (
                        f"{int(original_row_id)}:{perturbation_type}:"
                        f"{perturbation_counts[perturbation_type]}"
                    ),
                    "perturbation_type": perturbation_type,
                    "original_url": original_url,
                    "perturbed_url": attempt.perturbed_url,
                    "label": 1,
                    "equivalence_passed": True,
                    "original_network_key": json.dumps(
                        attempt.original_network_key,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    "perturbed_network_key": json.dumps(
                        attempt.perturbed_network_key,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    "skip_reason": "",
                }
            )

    robust_df = pd.DataFrame(
        rows,
        columns=[
            "original_row_id",
            "perturbation_id",
            "perturbation_type",
            "original_url",
            "perturbed_url",
            "label",
            "equivalence_passed",
            "original_network_key",
            "perturbed_network_key",
            "skip_reason",
        ],
    )
    manifest = {
        "source_split": "test",
        "source_rows": int(len(test_df)),
        "source_phishing_rows": int(len(phishing_df)),
        "generated_variants": int(len(robust_df)),
        "perturbation_counts": perturbation_counts,
        "skipped_counts": skipped_counts,
        "skipped_reason_counts": skipped_reason_counts,
        "generation_version": GENERATION_VERSION,
    }
    return robust_df, manifest


def perturb_url(url: str, perturbation_type: str) -> PerturbationAttempt:
    if perturbation_type == "scheme_case":
        return _validated_attempt(url, perturbation_type, _scheme_case(url))
    if perturbation_type == "hostname_case":
        return _validated_attempt(url, perturbation_type, _hostname_case(url))
    if perturbation_type == "default_port_explicit":
        return _validated_attempt(url, perturbation_type, _default_port_explicit(url))
    if perturbation_type == "empty_fragment":
        return _validated_attempt(url, perturbation_type, _empty_fragment(url))
    if perturbation_type == "composed_safe":
        return _validated_attempt(url, perturbation_type, _composed_safe(url))
    raise ValueError(f"Perturbacao desconhecida: {perturbation_type}")


def dataset_fingerprint(df: pd.DataFrame) -> str:
    payload = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validated_attempt(
    url: str,
    perturbation_type: str,
    result: tuple[str | None, str],
) -> PerturbationAttempt:
    perturbed_url, skip_reason = result
    original_key = _safe_network_key(url)
    perturbed_key = _safe_network_key(perturbed_url) if perturbed_url else None
    passed = bool(
        perturbed_url
        and original_key is not None
        and perturbed_key is not None
        and original_key == perturbed_key
        and perturbed_url != url
    )
    if not passed and not skip_reason:
        skip_reason = "network_key_mismatch_or_identical"
    return PerturbationAttempt(
        perturbation_type=perturbation_type,
        perturbed_url=perturbed_url if passed else None,
        equivalence_passed=passed,
        skip_reason=skip_reason,
        original_network_key=original_key,
        perturbed_network_key=perturbed_key,
    )


def _scheme_case(url: str) -> tuple[str | None, str]:
    parsed = _parse_url_for_perturbation(url)
    if parsed.scheme not in {"http", "https"}:
        return None, "scheme_not_explicit_http_https"
    return parsed._replace(scheme=parsed.scheme.upper()).geturl(), ""


def _hostname_case(url: str) -> tuple[str | None, str]:
    parsed = _parse_url_for_perturbation(url)
    if not parsed.netloc or not parsed.hostname:
        return None, "hostname_unavailable"
    transformed_hostname = _alternating_case(parsed.hostname)
    if transformed_hostname == parsed.hostname:
        return None, "hostname_has_no_alphabetic_character"
    return _replace_hostname(parsed, transformed_hostname).geturl(), ""


def _default_port_explicit(url: str) -> tuple[str | None, str]:
    parsed = _parse_url_for_perturbation(url)
    if parsed.scheme not in {"http", "https"}:
        return None, "scheme_not_explicit_http_https"
    try:
        explicit_port = parsed.port
    except ValueError:
        return None, "invalid_port"
    default_port = 80 if parsed.scheme == "http" else 443
    if explicit_port is None:
        return _replace_netloc_port(parsed, default_port).geturl(), ""
    if explicit_port == default_port:
        return _replace_netloc_port(parsed, None).geturl(), ""
    return None, "non_default_port"


def _empty_fragment(url: str) -> tuple[str | None, str]:
    parsed = _parse_url_for_perturbation(url)
    if parsed.fragment:
        return None, "fragment_already_present"
    if url.endswith("#"):
        return None, "empty_fragment_already_present"
    return url + "#", ""


def _composed_safe(url: str) -> tuple[str | None, str]:
    current = url
    applied = False
    for transform in [_scheme_case, _hostname_case, _default_port_explicit, _empty_fragment]:
        candidate, _reason = transform(current)
        if candidate is not None and _safe_network_key(url) == _safe_network_key(candidate):
            current = candidate
            applied = True
    if not applied:
        return None, "no_applicable_component"
    return current, ""


def _parse_url_for_perturbation(url: str) -> SplitResult:
    clean_url = str(url).strip()
    if clean_url.startswith("//"):
        return urlsplit(clean_url)
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", clean_url):
        return urlsplit(clean_url)
    return urlsplit("//" + clean_url)


def _safe_network_key(url: str | None) -> tuple[Any, ...] | None:
    if url is None:
        return None
    try:
        return network_key(url)
    except ValueError:
        return None


def _effective_port(parsed: SplitResult) -> int | None:
    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise ValueError("Porta invalida na URL.") from exc
    if explicit_port is not None:
        return int(explicit_port)
    scheme = parsed.scheme.lower()
    if scheme == "http":
        return 80
    if scheme == "https":
        return 443
    return None


def _alternating_case(hostname: str) -> str:
    output = []
    alpha_index = 0
    for char in hostname:
        if char.isalpha():
            output.append(char.upper() if alpha_index % 2 == 0 else char.lower())
            alpha_index += 1
        else:
            output.append(char)
    return "".join(output)


def _replace_hostname(parsed: SplitResult, hostname: str) -> SplitResult:
    username = parsed.username
    password = parsed.password
    auth = ""
    if username is not None:
        auth = username
        if password is not None:
            auth += f":{password}"
        auth += "@"
    host = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    try:
        port = parsed.port
    except ValueError:
        port = None
    port_suffix = f":{port}" if port is not None else ""
    return parsed._replace(netloc=f"{auth}{host}{port_suffix}")


def _replace_netloc_port(parsed: SplitResult, port: int | None) -> SplitResult:
    if not parsed.netloc or not parsed.hostname:
        return parsed
    netloc_without_auth = parsed.netloc.rsplit("@", maxsplit=1)[-1]
    auth_prefix = ""
    if "@" in parsed.netloc:
        auth_prefix = parsed.netloc[: len(parsed.netloc) - len(netloc_without_auth)]

    if port is not None:
        return parsed._replace(netloc=f"{parsed.netloc}:{port}")

    if netloc_without_auth.startswith("["):
        closing_index = netloc_without_auth.find("]")
        if closing_index == -1:
            return parsed
        host_text = netloc_without_auth[: closing_index + 1]
        return parsed._replace(netloc=f"{auth_prefix}{host_text}")

    host_text = netloc_without_auth.rsplit(":", maxsplit=1)[0]
    return parsed._replace(netloc=f"{auth_prefix}{host_text}")
