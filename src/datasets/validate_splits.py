from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    EXTERNAL_DATA_PATH,
    LEGITPHISH_CLEAN_PATH,
    PHISHTANK_CLEAN_PATH,
    PHRESHPHISH_CLEAN_PATH,
    RANDOM_STATE,
    SPLIT_VALIDATION_REPORT_PATH,
    TEMPORAL_DATA_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
)
from src.datasets.split_data import (
    PHRESHPHISH_TEST_SOURCE,
    PHRESHPHISH_TRAIN_SOURCE,
    REQUIRED_COLUMNS,
    VALIDATION_RATIO,
)


class SplitValidationError(ValueError):
    """Erro de validacao que indica possivel vazamento ou split invalido."""


def validate_experimental_splits() -> dict[str, Any]:
    """
    Valida os cinco conjuntos experimentais e grava um relatorio JSON.
    """
    splits = {
        "train": _read_standard_dataset(TRAIN_DATA_PATH, "treino"),
        "validation": _read_standard_dataset(VALIDATION_DATA_PATH, "validacao"),
        "test": _read_standard_dataset(TEST_DATA_PATH, "teste"),
        "external_legitphish": _read_standard_dataset(
            EXTERNAL_DATA_PATH,
            "LegitPhish externo",
        ),
        "temporal_phishtank": _read_standard_dataset(
            TEMPORAL_DATA_PATH,
            "PhishTank temporal",
        ),
    }

    originals = {
        "phreshphish": _read_standard_dataset(PHRESHPHISH_CLEAN_PATH, "PhreshPhish"),
        "legitphish": _read_standard_dataset(LEGITPHISH_CLEAN_PATH, "LegitPhish"),
        "phishtank": _read_standard_dataset(PHISHTANK_CLEAN_PATH, "PhishTank"),
    }

    report: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "validation_ratio": VALIDATION_RATIO,
        "datasets": {},
        "class_distribution": {},
        "internal_overlaps": {},
        "external_overlaps_before_filtering": {},
        "external_overlaps_after_filtering": {},
        "duplicate_urls": {},
        "conflicting_labels": {},
        "partition_integrity": {},
        "source_integrity": {},
        "external_dataset_integrity": {},
        "temporal_date_range": {},
        "split_distribution_check": {},
        "validation_errors": [],
        "validation_passed": False,
    }

    errors: list[str] = []

    for name, df in splits.items():
        report["datasets"][name] = _dataset_summary(df)
        report["class_distribution"][name] = _label_distribution(df)
        report["duplicate_urls"][name] = _duplicate_url_summary(df)
        report["conflicting_labels"][name] = _conflicting_label_summary(df)

    report["internal_overlaps"] = _internal_overlap_report(
        splits["train"],
        splits["validation"],
        splits["test"],
    )

    internal_urls = _combined_url_keys(
        [splits["train"], splits["validation"], splits["test"]]
    )

    report["external_overlaps_before_filtering"] = {
        "legitphish_vs_internal_phreshphish": _overlap_summary(
            _url_keys(originals["legitphish"]),
            internal_urls,
        ),
        "phishtank_vs_internal_phreshphish": _overlap_summary(
            _url_keys(originals["phishtank"]),
            internal_urls,
        ),
    }

    report["external_overlaps_after_filtering"] = {
        "external_legitphish_vs_internal_phreshphish": _overlap_summary(
            _url_keys(splits["external_legitphish"]),
            internal_urls,
        ),
        "temporal_phishtank_vs_internal_phreshphish": _overlap_summary(
            _url_keys(splits["temporal_phishtank"]),
            internal_urls,
        ),
    }

    report["temporal_date_range"] = _date_range_summary(
        splits["temporal_phishtank"],
        "collected_at",
    )
    report["split_distribution_check"] = _split_distribution_check(
        originals["phreshphish"],
        splits["train"],
        splits["validation"],
    )
    report["partition_integrity"] = _partition_integrity_report(
        originals["phreshphish"],
        splits["train"],
        splits["validation"],
        splits["test"],
    )
    report["source_integrity"] = _source_integrity_report(splits)
    report["external_dataset_integrity"] = _external_dataset_integrity_report(
        originals["legitphish"],
        originals["phishtank"],
        splits["external_legitphish"],
        splits["temporal_phishtank"],
        internal_urls,
    )

    _collect_fatal_errors(splits, report, errors)

    report["validation_errors"] = errors
    report["validation_passed"] = not errors
    _save_report(report)

    if errors:
        raise SplitValidationError(
            "Validacao dos splits falhou:\n- " + "\n- ".join(errors)
        )

    print("Validacao dos splits concluida com sucesso.")
    print(f"Relatorio salvo em: {SPLIT_VALIDATION_REPORT_PATH}")
    return report


def _read_standard_dataset(path: Path, dataset_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Arquivo ausente para {dataset_name}: {path}")

    df = pd.read_csv(path)
    _validate_columns_and_labels(df, dataset_name)

    normalized_df = df.copy()
    normalized_df["url"] = normalized_df["url"].astype(str).str.strip()
    normalized_df["label"] = pd.to_numeric(
        normalized_df["label"],
        errors="raise",
    ).astype(int)
    normalized_df["source"] = normalized_df["source"].astype(str).str.strip()
    normalized_df["collected_at"] = pd.to_datetime(
        normalized_df["collected_at"],
        errors="coerce",
    )
    return normalized_df


def _validate_columns_and_labels(df: pd.DataFrame, dataset_name: str) -> None:
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"{dataset_name} nao contem colunas obrigatorias: {sorted(missing_columns)}"
        )

    if df["url"].isna().any():
        missing_count = int(df["url"].isna().sum())
        raise ValueError(f"{dataset_name} contem {missing_count} URLs ausentes.")

    stripped_urls = df["url"].astype(str).str.strip()
    empty_url_count = int((stripped_urls == "").sum())
    if empty_url_count:
        raise ValueError(
            f"{dataset_name} contem {empty_url_count} URLs vazias apos strip()."
        )

    labels = pd.to_numeric(df["label"], errors="coerce")
    if labels.isna().any():
        raise ValueError(f"{dataset_name} contem rotulos ausentes ou nao numericos.")

    invalid_labels = sorted(labels[~labels.isin([0, 1])].unique().tolist())
    if invalid_labels:
        raise ValueError(f"{dataset_name} contem rotulos invalidos: {invalid_labels}")


def _dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "total_rows": int(len(df)),
        "columns": df.columns.tolist(),
        "missing_values": {
            column: int(df[column].isna().sum())
            for column in df.columns
        },
        "source_distribution": _value_counts(df["source"]),
    }


def _label_distribution(df: pd.DataFrame) -> dict[str, Any]:
    counts = df["label"].value_counts().to_dict()
    total = len(df)
    phishing = int(counts.get(1, 0))
    legitimate = int(counts.get(0, 0))
    return {
        "0": legitimate,
        "1": phishing,
        "phishing_percentage": round((phishing / total) * 100, 4) if total else 0.0,
    }


def _duplicate_url_summary(df: pd.DataFrame) -> dict[str, Any]:
    keys = _url_keys(df)
    duplicate_mask = keys.duplicated(keep=False)
    examples = sorted(keys[duplicate_mask].unique().tolist())[:10]
    return {
        "duplicated_row_count": int(keys.duplicated().sum()),
        "duplicated_unique_url_count": int(keys[duplicate_mask].nunique()),
        "examples": examples,
    }


def _conflicting_label_summary(df: pd.DataFrame) -> dict[str, Any]:
    work_df = pd.DataFrame({
        "url_key": _url_keys(df),
        "label": df["label"],
    })
    label_counts = work_df.groupby("url_key")["label"].nunique()
    conflicting_urls = label_counts[label_counts > 1].index.tolist()
    return {
        "conflicting_url_count": int(len(conflicting_urls)),
        "examples": sorted(conflicting_urls)[:10],
    }


def _internal_overlap_report(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    train_urls = _url_keys(train_df)
    validation_urls = _url_keys(validation_df)
    test_urls = _url_keys(test_df)

    return {
        "train_validation": _overlap_summary(train_urls, set(validation_urls)),
        "train_test": _overlap_summary(train_urls, set(test_urls)),
        "validation_test": _overlap_summary(validation_urls, set(test_urls)),
    }


def _split_distribution_check(
    phreshphish_df: pd.DataFrame,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> dict[str, Any]:
    original_train_df = phreshphish_df[
        phreshphish_df["source"] == PHRESHPHISH_TRAIN_SOURCE
    ].copy()

    by_label: dict[str, Any] = {}
    class_ratio_passed = True
    for label in [0, 1]:
        original_count = int((original_train_df["label"] == label).sum())
        train_count = int((train_df["label"] == label).sum())
        validation_count = int((validation_df["label"] == label).sum())
        expected_validation_count = original_count * VALIDATION_RATIO
        ratio_within_rounding = abs(validation_count - expected_validation_count) <= 1
        class_ratio_passed = class_ratio_passed and ratio_within_rounding
        by_label[str(label)] = {
            "original_count": original_count,
            "train_count": train_count,
            "validation_count": validation_count,
            "validation_ratio": round(
                validation_count / original_count,
                6,
            ) if original_count else None,
            "expected_validation_count": expected_validation_count,
            "ratio_within_rounding_tolerance": ratio_within_rounding,
        }

    total_matches = int(len(train_df) + len(validation_df)) == int(len(original_train_df))

    return {
        "expected_validation_ratio": VALIDATION_RATIO,
        "original_phreshphish_train_rows": int(len(original_train_df)),
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(validation_df)),
        "train_plus_validation_rows": int(len(train_df) + len(validation_df)),
        "total_matches_original": total_matches,
        "class_ratios_within_rounding_tolerance": class_ratio_passed,
        "by_label": by_label,
    }


def _partition_integrity_report(
    phreshphish_df: pd.DataFrame,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    original_train_df = phreshphish_df[
        phreshphish_df["source"] == PHRESHPHISH_TRAIN_SOURCE
    ]
    original_test_df = phreshphish_df[
        phreshphish_df["source"] == PHRESHPHISH_TEST_SOURCE
    ]

    train_validation_df = pd.concat([train_df, validation_df], ignore_index=True)

    return {
        "phreshphish_train": _exact_partition_summary(
            original_df=original_train_df,
            split_df=train_validation_df,
        ),
        "phreshphish_test": _exact_partition_summary(
            original_df=original_test_df,
            split_df=test_df,
        ),
    }


def _exact_partition_summary(
    original_df: pd.DataFrame,
    split_df: pd.DataFrame,
) -> dict[str, Any]:
    original_urls = set(_url_keys(original_df).tolist())
    split_urls = set(_url_keys(split_df).tolist())
    missing_urls = sorted(original_urls - split_urls)
    extra_urls = sorted(split_urls - original_urls)
    original_count = int(len(original_df))
    split_count = int(len(split_df))

    return {
        "original_count": original_count,
        "split_count": split_count,
        "missing_count": int(len(missing_urls)),
        "extra_count": int(len(extra_urls)),
        "missing_examples": missing_urls[:20],
        "extra_examples": extra_urls[:20],
        "count_matches": original_count == split_count,
        "passed": (
            original_count == split_count
            and not missing_urls
            and not extra_urls
        ),
    }


def _source_integrity_report(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    expected_sources = {
        "train": {PHRESHPHISH_TRAIN_SOURCE},
        "validation": {PHRESHPHISH_TRAIN_SOURCE},
        "test": {PHRESHPHISH_TEST_SOURCE},
        "external_legitphish": {"legitphish"},
        "temporal_phishtank": {"phishtank"},
    }

    report: dict[str, Any] = {}
    for split_name, allowed_sources in expected_sources.items():
        actual_sources = set(splits[split_name]["source"].unique())
        unexpected_sources = sorted(actual_sources - allowed_sources)
        missing_expected_sources = sorted(allowed_sources - actual_sources)
        report[split_name] = {
            "expected_sources": sorted(allowed_sources),
            "actual_sources": sorted(actual_sources),
            "unexpected_sources": unexpected_sources,
            "missing_expected_sources": missing_expected_sources,
            "passed": not unexpected_sources and not missing_expected_sources,
        }

    return report


def _external_dataset_integrity_report(
    legitphish_original_df: pd.DataFrame,
    phishtank_original_df: pd.DataFrame,
    external_legitphish_df: pd.DataFrame,
    temporal_phishtank_df: pd.DataFrame,
    internal_urls: set[str],
) -> dict[str, Any]:
    return {
        "external_legitphish": _filtered_external_integrity_summary(
            original_df=legitphish_original_df,
            filtered_df=external_legitphish_df,
            internal_urls=internal_urls,
        ),
        "temporal_phishtank": _filtered_external_integrity_summary(
            original_df=phishtank_original_df,
            filtered_df=temporal_phishtank_df,
            internal_urls=internal_urls,
        ),
    }


def _filtered_external_integrity_summary(
    original_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    internal_urls: set[str],
) -> dict[str, Any]:
    original_keys = _url_keys(original_df)
    filtered_keys = _url_keys(filtered_df)
    overlap_urls = set(original_keys.tolist()) & internal_urls
    expected_df = original_df.loc[~original_keys.isin(internal_urls)]
    expected_urls = set(_url_keys(expected_df).tolist())
    found_urls = set(filtered_keys.tolist())
    missing_urls = sorted(expected_urls - found_urls)
    extra_urls = sorted(found_urls - expected_urls)

    original_count = int(len(original_df))
    overlap_count = int(original_keys.isin(internal_urls).sum())
    expected_count = int(len(expected_df))
    found_count = int(len(filtered_df))

    return {
        "original_count": original_count,
        "overlap_count": overlap_count,
        "overlap_unique_url_count": int(len(overlap_urls)),
        "expected_count_after_filtering": expected_count,
        "found_count": found_count,
        "missing_expected_url_count": int(len(missing_urls)),
        "extra_url_count": int(len(extra_urls)),
        "missing_examples": missing_urls[:20],
        "extra_examples": extra_urls[:20],
        "count_matches_expected": expected_count == found_count,
        "passed": (
            expected_count == found_count
            and not missing_urls
            and not extra_urls
        ),
    }


def _date_range_summary(df: pd.DataFrame, column: str) -> dict[str, Any]:
    dates = pd.to_datetime(df[column], errors="coerce")
    valid_dates = dates.dropna()
    return {
        "valid_count": int(valid_dates.count()),
        "missing_count": int(dates.isna().sum()),
        "min": str(valid_dates.min()) if not valid_dates.empty else None,
        "max": str(valid_dates.max()) if not valid_dates.empty else None,
    }


def _collect_fatal_errors(
    splits: dict[str, pd.DataFrame],
    report: dict[str, Any],
    errors: list[str],
) -> None:
    for split_name, duplicate_report in report["duplicate_urls"].items():
        duplicated_count = duplicate_report["duplicated_unique_url_count"]
        if duplicated_count > 0:
            errors.append(
                f"{split_name} contem {duplicated_count} URLs duplicadas. "
                f"Exemplos: {duplicate_report['examples']}."
            )

    for split_name, conflict_report in report["conflicting_labels"].items():
        conflicting_count = conflict_report["conflicting_url_count"]
        if conflicting_count > 0:
            errors.append(
                f"{split_name} contem {conflicting_count} URLs com rotulos conflitantes. "
                f"Exemplos: {conflict_report['examples']}."
            )

    for overlap_name, overlap in report["internal_overlaps"].items():
        if overlap["count"] > 0:
            errors.append(f"Sobreposicao interna detectada em {overlap_name}.")

    for overlap_name, overlap in report["external_overlaps_after_filtering"].items():
        if overlap["count"] > 0:
            errors.append(f"Sobreposicao externa remanescente em {overlap_name}.")

    for split_name in ["train", "validation"]:
        labels = set(splits[split_name]["label"].unique())
        if labels != {0, 1}:
            errors.append(
                f"{split_name} nao contem as duas classes 0 e 1: {sorted(labels)}."
            )

    split_distribution = report["split_distribution_check"]
    if not split_distribution["total_matches_original"]:
        errors.append(
            "len(train) + len(validation) difere do total original de "
            "phreshphish_train."
        )
    if not split_distribution["class_ratios_within_rounding_tolerance"]:
        errors.append(
            "A proporcao de validacao por classe excede a tolerancia de arredondamento."
        )

    for partition_name, partition_report in report["partition_integrity"].items():
        if not partition_report["passed"]:
            errors.append(
                f"Integridade da particao {partition_name} falhou: "
                f"original={partition_report['original_count']}, "
                f"split={partition_report['split_count']}, "
                f"ausentes={partition_report['missing_count']}, "
                f"extras={partition_report['extra_count']}, "
                f"exemplos_ausentes={partition_report['missing_examples']}, "
                f"exemplos_extras={partition_report['extra_examples']}."
            )

    for split_name, source_report in report["source_integrity"].items():
        if not source_report["passed"]:
            errors.append(
                f"Integridade de source falhou em {split_name}: "
                f"esperado={source_report['expected_sources']}, "
                f"encontrado={source_report['actual_sources']}, "
                f"inesperados={source_report['unexpected_sources']}, "
                f"ausentes={source_report['missing_expected_sources']}."
            )

    for dataset_name, integrity_report in report["external_dataset_integrity"].items():
        if not integrity_report["passed"]:
            errors.append(
                f"Integridade externa falhou em {dataset_name}: "
                f"original={integrity_report['original_count']}, "
                f"sobreposicoes={integrity_report['overlap_count']}, "
                f"esperado={integrity_report['expected_count_after_filtering']}, "
                f"encontrado={integrity_report['found_count']}, "
                f"ausentes={integrity_report['missing_expected_url_count']}, "
                f"extras={integrity_report['extra_url_count']}, "
                f"exemplos_ausentes={integrity_report['missing_examples']}, "
                f"exemplos_extras={integrity_report['extra_examples']}."
            )

    train_sources = set(splits["train"]["source"].astype(str).str.lower())
    if any("legitphish" in source for source in train_sources):
        errors.append("LegitPhish encontrado no treino.")
    if any("phishtank" in source for source in train_sources):
        errors.append("PhishTank encontrado no treino.")

    for split_name in ["train", "validation"]:
        source_count = int(
            (splits[split_name]["source"] == PHRESHPHISH_TEST_SOURCE).sum()
        )
        if source_count:
            errors.append(
                f"{split_name} contem {source_count} registros do teste oficial."
            )

    test_train_source_count = int(
        (splits["test"]["source"] == PHRESHPHISH_TRAIN_SOURCE).sum()
    )
    if test_train_source_count:
        errors.append(
            f"teste contem {test_train_source_count} registros de phreshphish_train."
        )


def _value_counts(series: pd.Series) -> dict[str, int]:
    return {
        str(key): int(value)
        for key, value in series.value_counts(dropna=False).to_dict().items()
    }


def _url_keys(df_or_series) -> pd.Series:
    if isinstance(df_or_series, pd.Series):
        return df_or_series.astype(str).str.strip()
    return df_or_series["url"].astype(str).str.strip()


def _combined_url_keys(dfs: list[pd.DataFrame]) -> set[str]:
    urls: set[str] = set()
    for df in dfs:
        urls.update(_url_keys(df).tolist())
    return urls


def _overlap_summary(left_urls: pd.Series, right_urls: set[str]) -> dict[str, Any]:
    overlaps = sorted(set(left_urls.tolist()) & right_urls)
    return {
        "count": int(len(overlaps)),
        "examples": overlaps[:20],
    }


def _save_report(report: dict[str, Any]) -> None:
    SPLIT_VALIDATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLIT_VALIDATION_REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    try:
        validate_experimental_splits()
    except SplitValidationError as exc:
        print(exc)
        raise SystemExit(1) from exc
