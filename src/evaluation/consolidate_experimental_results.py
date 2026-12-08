import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    BASELINE_VS_TUNED_SUMMARY_PATH,
    CONSOLIDATED_FIGURES_DIR,
    CONSOLIDATED_METRICS_DIR,
    CONSOLIDATION_MANIFEST_PATH,
    EXTERNAL_VALIDATION_RESULTS_PATH,
    FALSE_NEGATIVE_SUMMARY_PATH,
    GENERALIZATION_SUMMARY_PATH,
    INTERNAL_TEST_VS_EXTERNAL_PATH,
    MAIN_EXPERIMENTAL_COMPARISON_PATH,
    MODEL_PROFILES_PATH,
    MODEL_RESULTS_PATH,
    MODEL_ROBUSTNESS_SUMMARY_PATH,
    OFFICIAL_TEST_RESULTS_PATH,
    RANKING_METRICS_SUMMARY_PATH,
    RECALL_GENERALIZATION_SUMMARY_PATH,
    RECALL_PRECISION_TRADEOFF_PATH,
    RECALL_TARGET_SUMMARY_PATH,
    REPRESENTATION_COMPARISON_PATH,
    ROBUSTNESS_COMPARISON_PATH,
    ROBUSTNESS_RESULTS_PATH,
    SCENARIO_RECALL_MATRIX_PATH,
    TEMPORAL_AGE_BUCKET_RESULTS_PATH,
    TEMPORAL_COMPARISON_PATH,
    TEMPORAL_GENERALIZATION_RECALL_SUMMARY_PATH,
    TEMPORAL_MONTHLY_RESULTS_PATH,
    TEMPORAL_RESULTS_PATH,
    THRESHOLD_SELECTION_PATH,
)
from src.training.results_registry import artifact_sha256

PRIMARY_OPERATING_POINT = "recall95_tuned"
BASELINE_OPERATING_POINT = "baseline"
TARGET_RECALL = 0.95

EXPECTED_EXPERIMENTS = [
    ("LogisticRegression", "lexical"),
    ("LogisticRegression", "tfidf"),
    ("LinearSVC", "lexical"),
    ("LinearSVC", "tfidf"),
    ("RandomForestClassifier", "lexical"),
    ("XGBClassifier", "lexical"),
]

SOURCE_FILES = {
    "model_results": MODEL_RESULTS_PATH,
    "threshold_selection": THRESHOLD_SELECTION_PATH,
    "official_test_results": OFFICIAL_TEST_RESULTS_PATH,
    "external_validation_results": EXTERNAL_VALIDATION_RESULTS_PATH,
    "internal_test_vs_external": INTERNAL_TEST_VS_EXTERNAL_PATH,
    "robustness_results": ROBUSTNESS_RESULTS_PATH,
    "model_robustness_summary": MODEL_ROBUSTNESS_SUMMARY_PATH,
    "temporal_results": TEMPORAL_RESULTS_PATH,
    "temporal_monthly_results": TEMPORAL_MONTHLY_RESULTS_PATH,
    "temporal_age_bucket_results": TEMPORAL_AGE_BUCKET_RESULTS_PATH,
    "temporal_generalization_recall_summary": TEMPORAL_GENERALIZATION_RECALL_SUMMARY_PATH,
}

CONSOLIDATED_CSV_FILES = {
    "recall_generalization_summary": RECALL_GENERALIZATION_SUMMARY_PATH,
    "false_negative_summary": FALSE_NEGATIVE_SUMMARY_PATH,
    "ranking_metrics_summary": RANKING_METRICS_SUMMARY_PATH,
    "baseline_vs_tuned_summary": BASELINE_VS_TUNED_SUMMARY_PATH,
    "recall_precision_tradeoff": RECALL_PRECISION_TRADEOFF_PATH,
    "robustness_comparison": ROBUSTNESS_COMPARISON_PATH,
    "temporal_comparison": TEMPORAL_COMPARISON_PATH,
    "main_experimental_comparison": MAIN_EXPERIMENTAL_COMPARISON_PATH,
    "model_profiles": MODEL_PROFILES_PATH,
    "recall_target_summary": RECALL_TARGET_SUMMARY_PATH,
    "representation_comparison": REPRESENTATION_COMPARISON_PATH,
    "scenario_recall_matrix": SCENARIO_RECALL_MATRIX_PATH,
}

FIGURE_FILES = {
    "recall_by_scenario": CONSOLIDATED_FIGURES_DIR / "figura_1_recall_por_cenario.png",
    "robustness": CONSOLIDATED_FIGURES_DIR / "figura_2_robustez.png",
    "monthly_temporal_recall": CONSOLIDATED_FIGURES_DIR
    / "figura_3_recall_temporal_mensal.png",
}


def consolidate_experimental_results() -> dict[str, Any]:
    source_fingerprints_before = fingerprint_files(SOURCE_FILES)
    frames = load_source_frames()
    validation_errors = validate_source_integrity(frames)
    if validation_errors:
        manifest = build_manifest(
            source_fingerprints_before=source_fingerprints_before,
            generated_files={},
            generated_fingerprints={},
            validation_errors=validation_errors,
        )
        write_manifest(manifest)
        raise ValueError("Consolidacao invalida: " + "; ".join(validation_errors))

    CONSOLIDATED_METRICS_DIR.mkdir(parents=True, exist_ok=True)
    CONSOLIDATED_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    tables = build_consolidated_tables(frames)
    validate_consolidated_tables(tables)
    write_tables(tables)
    write_figures(tables, frames)

    source_fingerprints_after = fingerprint_files(SOURCE_FILES)
    preservation_errors = [
        f"Fonte modificada durante consolidacao: {name}"
        for name in SOURCE_FILES
        if source_fingerprints_before[name] != source_fingerprints_after[name]
    ]
    if preservation_errors:
        raise ValueError("; ".join(preservation_errors))

    generated_files = {
        **{name: str(path) for name, path in CONSOLIDATED_CSV_FILES.items()},
        **{name: str(path) for name, path in FIGURE_FILES.items()},
    }
    generated_fingerprints = fingerprint_files(
        {name: Path(path) for name, path in generated_files.items()}
    )
    manifest = build_manifest(
        source_fingerprints_before=source_fingerprints_before,
        generated_files=generated_files,
        generated_fingerprints=generated_fingerprints,
        validation_errors=[],
    )
    write_manifest(manifest)
    return manifest


def load_source_frames() -> dict[str, pd.DataFrame]:
    frames = {}
    for name, path in SOURCE_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Arquivo obrigatorio ausente: {path}")
        frames[name] = pd.read_csv(path)
    return frames


def fingerprint_files(files: dict[str, Path]) -> dict[str, str]:
    return {name: artifact_sha256(path) for name, path in files.items()}


def validate_source_integrity(frames: dict[str, pd.DataFrame]) -> list[str]:
    errors: list[str] = []
    required_columns = {
        "model_results": {
            "experiment_id",
            "model",
            "representation",
            "recall",
            "fnr",
            "precision",
            "average_precision",
            "pr_auc",
            "fp",
            "fn",
            "model_fingerprint",
        },
        "threshold_selection": {
            "source_baseline_experiment",
            "model",
            "representation",
            "selected_threshold",
            "selected_recall",
            "selected_fnr",
            "selected_precision",
            "selected_fn",
            "selected_fp",
            "target_recall_achieved",
        },
        "official_test_results": common_result_columns(),
        "external_validation_results": common_result_columns(),
        "model_robustness_summary": {
            "model",
            "representation",
            "operating_point",
            "source_original_recall",
            "aggregate_perturbed_recall",
            "variant_weighted_recall_delta",
            "retained_detection_rate",
            "worst_case_url_robust_recall",
            "any_variant_evasion_rate",
        },
        "temporal_results": {
            "model",
            "representation",
            "operating_point",
            "recall",
            "fnr",
            "tp",
            "fn",
            "precision",
            "f1",
            "average_precision",
            "pr_auc",
        },
        "temporal_monthly_results": {
            "model",
            "representation",
            "operating_point",
            "year_month",
            "recall",
            "min_monthly_recall",
            "max_monthly_recall",
            "monthly_recall_range",
            "worst_month",
            "best_month",
        },
        "temporal_age_bucket_results": {
            "model",
            "representation",
            "operating_point",
            "age_bucket",
            "recall",
            "fnr",
        },
        "temporal_generalization_recall_summary": {
            "model",
            "representation",
            "validation_recall",
            "test_recall",
            "external_recall",
            "temporal_recall",
            "test_fnr",
            "external_fnr",
            "temporal_fnr",
        },
    }

    for name, columns in required_columns.items():
        missing = columns.difference(frames[name].columns)
        if missing:
            errors.append(f"{name} sem colunas obrigatorias: {sorted(missing)}")

    for name in [
        "model_results",
        "threshold_selection",
        "official_test_results",
        "external_validation_results",
        "model_robustness_summary",
        "temporal_results",
        "temporal_generalization_recall_summary",
    ]:
        errors.extend(validate_expected_models(frames[name], name))

    errors.extend(
        validate_operating_points(
            frames["official_test_results"], "official_test_results", {BASELINE_OPERATING_POINT, PRIMARY_OPERATING_POINT}
        )
    )
    errors.extend(
        validate_operating_points(
            frames["external_validation_results"],
            "external_validation_results",
            {BASELINE_OPERATING_POINT, PRIMARY_OPERATING_POINT},
        )
    )
    errors.extend(
        validate_operating_points(
            frames["temporal_results"], "temporal_results", {BASELINE_OPERATING_POINT, PRIMARY_OPERATING_POINT}
        )
    )
    errors.extend(
        validate_operating_points(
            frames["model_robustness_summary"],
            "model_robustness_summary",
            {BASELINE_OPERATING_POINT, PRIMARY_OPERATING_POINT},
        )
    )

    errors.extend(validate_no_duplicate_results(frames))
    errors.extend(validate_threshold_consistency(frames))
    errors.extend(validate_model_fingerprints(frames))
    errors.extend(validate_temporal_metric_scope(frames["temporal_results"]))
    errors.extend(validate_robustness_methodology(frames))
    return errors


def common_result_columns() -> set[str]:
    return {
        "experiment_id",
        "model",
        "representation",
        "operating_point",
        "threshold",
        "recall",
        "fnr",
        "precision",
        "f1",
        "average_precision",
        "pr_auc",
        "fp",
        "fn",
        "tp",
        "model_fingerprint",
        "frozen_thresholds_fingerprint",
    }


def validate_expected_models(df: pd.DataFrame, name: str) -> list[str]:
    pairs = set(zip(df["model"], df["representation"]))
    missing = [pair for pair in EXPECTED_EXPERIMENTS if pair not in pairs]
    extra = sorted(pair for pair in pairs if pair not in EXPECTED_EXPERIMENTS)
    errors = []
    if missing:
        errors.append(f"{name} sem experimentos esperados: {missing}")
    if extra:
        errors.append(f"{name} contem experimentos inesperados: {extra}")
    return errors


def validate_operating_points(
    df: pd.DataFrame, name: str, expected_operating_points: set[str]
) -> list[str]:
    errors = []
    points = set(df["operating_point"])
    if not expected_operating_points.issubset(points):
        errors.append(
            f"{name} sem operating points {sorted(expected_operating_points.difference(points))}"
        )
    return errors


def validate_no_duplicate_results(frames: dict[str, pd.DataFrame]) -> list[str]:
    errors = []
    for name in [
        "official_test_results",
        "external_validation_results",
        "temporal_results",
        "model_robustness_summary",
    ]:
        duplicated = frames[name].duplicated(
            subset=["model", "representation", "operating_point"], keep=False
        )
        if duplicated.any():
            errors.append(f"{name} contem duplicidade por modelo/representacao/op.")
    duplicated_thresholds = frames["threshold_selection"].duplicated(
        subset=["model", "representation"], keep=False
    )
    if duplicated_thresholds.any():
        errors.append("threshold_selection contem duplicidade por modelo/representacao.")
    return errors


def validate_threshold_consistency(frames: dict[str, pd.DataFrame]) -> list[str]:
    errors = []
    thresholds = frames["threshold_selection"].set_index(["model", "representation"])
    for name in ["official_test_results", "external_validation_results", "temporal_results"]:
        tuned = filter_op(frames[name], PRIMARY_OPERATING_POINT)
        for _, row in tuned.iterrows():
            key = (row["model"], row["representation"])
            expected = float(thresholds.loc[key, "selected_threshold"])
            if not np.isclose(float(row["threshold"]), expected):
                errors.append(f"Threshold tuned divergente em {name}: {key}")
    robust = filter_op(frames["model_robustness_summary"], PRIMARY_OPERATING_POINT)
    for _, row in robust.iterrows():
        key = (row["model"], row["representation"])
        expected = float(thresholds.loc[key, "selected_threshold"])
        if not np.isclose(float(row["threshold"]), expected):
            errors.append(f"Threshold tuned divergente em robustez: {key}")
    return errors


def validate_model_fingerprints(frames: dict[str, pd.DataFrame]) -> list[str]:
    errors = []
    model_fingerprints = frames["model_results"].set_index(
        ["model", "representation"]
    )["model_fingerprint"]
    for name in ["official_test_results", "external_validation_results", "temporal_results"]:
        for _, row in frames[name].iterrows():
            key = (row["model"], row["representation"])
            expected = str(model_fingerprints.loc[key])
            if str(row["model_fingerprint"]) != expected:
                errors.append(f"Fingerprint de modelo divergente em {name}: {key}")
    for name in ["official_test_results", "external_validation_results", "temporal_results"]:
        fingerprints = set(frames[name]["frozen_thresholds_fingerprint"].astype(str))
        if len(fingerprints) != 1:
            errors.append(f"{name} possui mais de um fingerprint de thresholds.")
    return errors


def validate_temporal_metric_scope(temporal_results: pd.DataFrame) -> list[str]:
    errors = []
    invalid_columns = ["precision", "f1", "accuracy", "average_precision", "pr_auc"]
    if not temporal_results[invalid_columns].isna().all().all():
        errors.append("Metricas de ranking/classificacao indevidas no temporal malicious-only.")
    return errors


def validate_robustness_methodology(frames: dict[str, pd.DataFrame]) -> list[str]:
    errors = []
    robust = frames["model_robustness_summary"]
    if "source_original_recall" not in robust.columns:
        errors.append("Robustez sem source_original_recall corrigido.")
    if "variant_weighted_recall_delta" not in robust.columns:
        errors.append("Robustez sem variant_weighted_recall_delta corrigido.")
    official = filter_op(frames["official_test_results"], PRIMARY_OPERATING_POINT).set_index(
        ["model", "representation"]
    )
    robust_tuned = filter_op(robust, PRIMARY_OPERATING_POINT)
    for _, row in robust_tuned.iterrows():
        key = (row["model"], row["representation"])
        if not np.isclose(
            float(row["source_original_recall"]), float(official.loc[key, "recall"])
        ):
            errors.append(f"source_original_recall diverge do teste oficial: {key}")
    return errors


def build_consolidated_tables(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    recall_summary = build_recall_generalization_summary(frames)
    robustness = build_robustness_comparison(frames)
    temporal = build_temporal_comparison(frames)
    tables = {
        "recall_generalization_summary": recall_summary,
        "false_negative_summary": build_false_negative_summary(frames),
        "ranking_metrics_summary": build_ranking_metrics_summary(frames),
        "baseline_vs_tuned_summary": build_baseline_vs_tuned_summary(frames),
        "recall_precision_tradeoff": build_recall_precision_tradeoff(frames),
        "robustness_comparison": robustness,
        "temporal_comparison": temporal,
        "main_experimental_comparison": build_main_experimental_comparison(
            recall_summary, robustness, temporal, frames
        ),
        "model_profiles": build_model_profiles(recall_summary, robustness, temporal),
        "recall_target_summary": build_recall_target_summary(recall_summary),
        "representation_comparison": build_representation_comparison(recall_summary),
        "scenario_recall_matrix": build_scenario_recall_matrix(recall_summary),
    }
    return tables


def build_recall_generalization_summary(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    thresholds = frames["threshold_selection"].set_index(["model", "representation"])
    test = filter_op(frames["official_test_results"], PRIMARY_OPERATING_POINT).set_index(
        ["model", "representation"]
    )
    external = filter_op(
        frames["external_validation_results"], PRIMARY_OPERATING_POINT
    ).set_index(["model", "representation"])
    temporal = filter_op(frames["temporal_results"], PRIMARY_OPERATING_POINT).set_index(
        ["model", "representation"]
    )

    rows = []
    for model, representation in EXPECTED_EXPERIMENTS:
        key = (model, representation)
        validation_recall = float(thresholds.loc[key, "selected_recall"])
        test_recall = float(test.loc[key, "recall"])
        external_recall = float(external.loc[key, "recall"])
        temporal_recall = float(temporal.loc[key, "recall"])
        row = {
            "model": model,
            "representation": representation,
            "selected_threshold": float(thresholds.loc[key, "selected_threshold"]),
            "validation_recall": validation_recall,
            "test_recall": test_recall,
            "external_recall": external_recall,
            "temporal_recall": temporal_recall,
            "validation_fnr": float(thresholds.loc[key, "selected_fnr"]),
            "test_fnr": float(test.loc[key, "fnr"]),
            "external_fnr": float(external.loc[key, "fnr"]),
            "temporal_fnr": float(temporal.loc[key, "fnr"]),
            "target_validation": validation_recall >= TARGET_RECALL,
            "target_test": test_recall >= TARGET_RECALL,
            "target_external": external_recall >= TARGET_RECALL,
            "target_temporal": temporal_recall >= TARGET_RECALL,
        }
        row["validation_to_test_recall_delta"] = test_recall - validation_recall
        row["test_to_external_recall_delta"] = external_recall - test_recall
        row["test_to_temporal_recall_delta"] = temporal_recall - test_recall
        rows.append(row)
    return pd.DataFrame(rows)


def build_false_negative_summary(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    thresholds = frames["threshold_selection"].set_index(["model", "representation"])
    test = filter_op(frames["official_test_results"], PRIMARY_OPERATING_POINT).set_index(
        ["model", "representation"]
    )
    external = filter_op(
        frames["external_validation_results"], PRIMARY_OPERATING_POINT
    ).set_index(["model", "representation"])
    temporal = filter_op(frames["temporal_results"], PRIMARY_OPERATING_POINT).set_index(
        ["model", "representation"]
    )
    rows = []
    for model, representation in EXPECTED_EXPERIMENTS:
        key = (model, representation)
        rows.append(
            {
                "model": model,
                "representation": representation,
                "validation_fn": int(thresholds.loc[key, "selected_fn"]),
                "test_fn": int(test.loc[key, "fn"]),
                "external_fn": int(external.loc[key, "fn"]),
                "temporal_fn": int(temporal.loc[key, "fn"]),
                "validation_fnr": float(thresholds.loc[key, "selected_fnr"]),
                "test_fnr": float(test.loc[key, "fnr"]),
                "external_fnr": float(external.loc[key, "fnr"]),
                "temporal_fnr": float(temporal.loc[key, "fnr"]),
            }
        )
    return pd.DataFrame(rows)


def build_ranking_metrics_summary(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    thresholds = frames["threshold_selection"].set_index(["model", "representation"])
    validation = frames["model_results"].set_index(["model", "representation"])
    test = filter_op(frames["official_test_results"], PRIMARY_OPERATING_POINT).set_index(
        ["model", "representation"]
    )
    external = filter_op(
        frames["external_validation_results"], PRIMARY_OPERATING_POINT
    ).set_index(["model", "representation"])
    rows = []
    for model, representation in EXPECTED_EXPERIMENTS:
        key = (model, representation)
        rows.append(
            {
                "model": model,
                "representation": representation,
                "validation_precision": float(thresholds.loc[key, "selected_precision"]),
                "test_precision": float(test.loc[key, "precision"]),
                "external_precision": float(external.loc[key, "precision"]),
                "validation_pr_auc": float(validation.loc[key, "pr_auc"]),
                "test_pr_auc": float(test.loc[key, "pr_auc"]),
                "external_pr_auc": float(external.loc[key, "pr_auc"]),
            }
        )
    return pd.DataFrame(rows)


def build_baseline_vs_tuned_summary(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    thresholds = frames["threshold_selection"].set_index(["model", "representation"])
    test = frames["official_test_results"].set_index(
        ["model", "representation", "operating_point"]
    )
    external = frames["external_validation_results"].set_index(
        ["model", "representation", "operating_point"]
    )
    temporal = frames["temporal_results"].set_index(
        ["model", "representation", "operating_point"]
    )
    rows = []
    for model, representation in EXPECTED_EXPERIMENTS:
        key = (model, representation)
        rows.append(
            {
                "model": model,
                "representation": representation,
                "validation_baseline_recall": float(thresholds.loc[key, "baseline_recall"]),
                "validation_tuned_recall": float(thresholds.loc[key, "selected_recall"]),
                "validation_baseline_fnr": float(thresholds.loc[key, "baseline_fnr"]),
                "validation_tuned_fnr": float(thresholds.loc[key, "selected_fnr"]),
                "test_baseline_recall": float(test.loc[key + (BASELINE_OPERATING_POINT,), "recall"]),
                "test_tuned_recall": float(test.loc[key + (PRIMARY_OPERATING_POINT,), "recall"]),
                "test_baseline_fnr": float(test.loc[key + (BASELINE_OPERATING_POINT,), "fnr"]),
                "test_tuned_fnr": float(test.loc[key + (PRIMARY_OPERATING_POINT,), "fnr"]),
                "external_baseline_recall": float(external.loc[key + (BASELINE_OPERATING_POINT,), "recall"]),
                "external_tuned_recall": float(external.loc[key + (PRIMARY_OPERATING_POINT,), "recall"]),
                "external_baseline_fnr": float(external.loc[key + (BASELINE_OPERATING_POINT,), "fnr"]),
                "external_tuned_fnr": float(external.loc[key + (PRIMARY_OPERATING_POINT,), "fnr"]),
                "temporal_baseline_recall": float(temporal.loc[key + (BASELINE_OPERATING_POINT,), "recall"]),
                "temporal_tuned_recall": float(temporal.loc[key + (PRIMARY_OPERATING_POINT,), "recall"]),
                "temporal_baseline_fnr": float(temporal.loc[key + (BASELINE_OPERATING_POINT,), "fnr"]),
                "temporal_tuned_fnr": float(temporal.loc[key + (PRIMARY_OPERATING_POINT,), "fnr"]),
            }
        )
    return pd.DataFrame(rows)


def build_recall_precision_tradeoff(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    thresholds = frames["threshold_selection"]
    for _, row in thresholds.iterrows():
        for op, prefix in [
            (BASELINE_OPERATING_POINT, "baseline"),
            (PRIMARY_OPERATING_POINT, "selected"),
        ]:
            rows.append(
                {
                    "model": row["model"],
                    "representation": row["representation"],
                    "dataset": "validation",
                    "operating_point": op,
                    "recall": float(row[f"{prefix}_recall"]),
                    "precision": float(row[f"{prefix}_precision"]),
                    "fnr": float(row[f"{prefix}_fnr"]),
                    "fp": int(row[f"{prefix}_fp"]),
                    "fn": int(row[f"{prefix}_fn"]),
                }
            )
    for dataset, frame_name in [
        ("test", "official_test_results"),
        ("external", "external_validation_results"),
    ]:
        for _, row in frames[frame_name].iterrows():
            rows.append(
                {
                    "model": row["model"],
                    "representation": row["representation"],
                    "dataset": dataset,
                    "operating_point": row["operating_point"],
                    "recall": float(row["recall"]),
                    "precision": float(row["precision"]),
                    "fnr": float(row["fnr"]),
                    "fp": int(row["fp"]),
                    "fn": int(row["fn"]),
                }
            )
    return sort_model_rows(pd.DataFrame(rows), extra=["dataset", "operating_point"])


def build_robustness_comparison(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    columns = [
        "model",
        "representation",
        "source_original_recall",
        "aggregate_perturbed_recall",
        "variant_weighted_recall_delta",
        "retained_detection_rate",
        "worst_case_url_robust_recall",
        "any_variant_evasion_rate",
    ]
    robust = filter_op(frames["model_robustness_summary"], PRIMARY_OPERATING_POINT)
    output = robust[columns].copy()
    return output.sort_values(
        ["worst_case_url_robust_recall", "model", "representation"],
        ascending=[False, True, True],
    ).reset_index(drop=True)


def build_temporal_comparison(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    general = frames["temporal_generalization_recall_summary"].set_index(
        ["model", "representation"]
    )
    monthly = filter_op(frames["temporal_monthly_results"], PRIMARY_OPERATING_POINT)
    monthly_summary = monthly.drop_duplicates(
        subset=["model", "representation"]
    ).set_index(["model", "representation"])
    rows = []
    for model, representation in EXPECTED_EXPERIMENTS:
        key = (model, representation)
        rows.append(
            {
                "model": model,
                "representation": representation,
                "test_recall": float(general.loc[key, "test_recall"]),
                "temporal_recall": float(general.loc[key, "temporal_recall"]),
                "test_to_temporal_recall_delta": float(general.loc[key, "temporal_recall"])
                - float(general.loc[key, "test_recall"]),
                "temporal_fnr": float(general.loc[key, "temporal_fnr"]),
                "min_monthly_recall": float(monthly_summary.loc[key, "min_monthly_recall"]),
                "max_monthly_recall": float(monthly_summary.loc[key, "max_monthly_recall"]),
                "monthly_recall_range": float(monthly_summary.loc[key, "monthly_recall_range"]),
                "worst_month": monthly_summary.loc[key, "worst_month"],
                "best_month": monthly_summary.loc[key, "best_month"],
            }
        )
    return pd.DataFrame(rows).sort_values("temporal_recall", ascending=False).reset_index(drop=True)


def build_main_experimental_comparison(
    recall_summary: pd.DataFrame,
    robustness: pd.DataFrame,
    temporal: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    ranking = build_ranking_metrics_summary(frames)
    main = recall_summary[
        [
            "model",
            "representation",
            "selected_threshold",
            "validation_recall",
            "test_recall",
            "external_recall",
            "temporal_recall",
            "test_fnr",
            "external_fnr",
            "temporal_fnr",
        ]
    ].rename(columns={"selected_threshold": "threshold"})
    main = main.merge(
        robustness[
            [
                "model",
                "representation",
                "worst_case_url_robust_recall",
                "retained_detection_rate",
                "any_variant_evasion_rate",
            ]
        ],
        on=["model", "representation"],
        how="left",
    )
    main = main.merge(
        ranking[
            [
                "model",
                "representation",
                "test_precision",
                "external_precision",
                "test_pr_auc",
                "external_pr_auc",
            ]
        ],
        on=["model", "representation"],
        how="left",
    )
    main = main.merge(
        temporal[
            [
                "model",
                "representation",
                "min_monthly_recall",
                "monthly_recall_range",
            ]
        ],
        on=["model", "representation"],
        how="left",
    )
    return main.sort_values("temporal_recall", ascending=False).reset_index(drop=True)


def build_model_profiles(
    recall_summary: pd.DataFrame, robustness: pd.DataFrame, temporal: pd.DataFrame
) -> pd.DataFrame:
    robust = robustness.set_index(["model", "representation"])
    temporal_idx = temporal.set_index(["model", "representation"])
    rows = []
    scenario_columns = {
        "validation": "validation_recall",
        "test": "test_recall",
        "external": "external_recall",
        "temporal": "temporal_recall",
    }
    for _, row in recall_summary.iterrows():
        recalls = {
            scenario: float(row[column]) for scenario, column in scenario_columns.items()
        }
        best = max(recalls, key=recalls.get)
        worst = min(recalls, key=recalls.get)
        key = (row["model"], row["representation"])
        rows.append(
            {
                "model": row["model"],
                "representation": row["representation"],
                "best_recall_scenario": best,
                "worst_recall_scenario": worst,
                "highest_recall": recalls[best],
                "lowest_recall": recalls[worst],
                "recall_range_across_validation_test_external_temporal": recalls[best]
                - recalls[worst],
                "target_095_scenarios_count": int(
                    sum(rec >= TARGET_RECALL for rec in recalls.values())
                ),
                "robust_worst_case_recall": float(
                    robust.loc[key, "worst_case_url_robust_recall"]
                ),
                "temporal_min_monthly_recall": float(
                    temporal_idx.loc[key, "min_monthly_recall"]
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["target_095_scenarios_count", "temporal_min_monthly_recall"],
        ascending=[False, False],
    ).reset_index(drop=True)


def build_recall_target_summary(recall_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in recall_summary.iterrows():
        targets = {
            "Validation": bool(row["target_validation"]),
            "Test": bool(row["target_test"]),
            "External": bool(row["target_external"]),
            "Temporal": bool(row["target_temporal"]),
        }
        output = {
            "Modelo": f'{row["model"]} {row["representation"]}',
            **{key: ("Sim" if value else "Nao") for key, value in targets.items()},
            "Total": int(sum(targets.values())),
        }
        rows.append(output)
    return pd.DataFrame(rows)


def build_representation_comparison(recall_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    comparable_models = ["LogisticRegression", "LinearSVC"]
    scenarios = ["validation", "test", "external", "temporal"]
    indexed = recall_summary.set_index(["model", "representation"])
    for model in comparable_models:
        for scenario in scenarios:
            lexical = float(indexed.loc[(model, "lexical"), f"{scenario}_recall"])
            tfidf = float(indexed.loc[(model, "tfidf"), f"{scenario}_recall"])
            rows.append(
                {
                    "model": model,
                    "scenario": scenario,
                    "lexical_recall": lexical,
                    "tfidf_recall": tfidf,
                    "recall_difference": lexical - tfidf,
                }
            )
    return pd.DataFrame(rows)


def build_scenario_recall_matrix(recall_summary: pd.DataFrame) -> pd.DataFrame:
    matrix = recall_summary[
        [
            "model",
            "representation",
            "validation_recall",
            "test_recall",
            "external_recall",
            "temporal_recall",
        ]
    ].rename(
        columns={
            "validation_recall": "Validation",
            "test_recall": "Test",
            "external_recall": "External",
            "temporal_recall": "Temporal",
        }
    )
    matrix.insert(0, "Modelo", matrix["model"] + " " + matrix["representation"])
    matrix = matrix.drop(columns=["model", "representation"])
    return matrix.sort_values("Temporal", ascending=False).reset_index(drop=True)


def validate_consolidated_tables(tables: dict[str, pd.DataFrame]) -> None:
    errors = []
    for name, df in tables.items():
        if df.empty:
            errors.append(f"Tabela consolidada vazia: {name}")
    main_columns = set(tables["main_experimental_comparison"].columns)
    forbidden = {
        "overall_score",
        "generalization_score",
        "robustness_score",
        "ranking_score",
        "weighted_score",
    }
    if main_columns.intersection(forbidden):
        errors.append("Score composto indevido na tabela principal.")
    if any("precision" in col for col in tables["temporal_comparison"].columns):
        errors.append("Temporal consolidado contem precision indevida.")
    if errors:
        raise ValueError("; ".join(errors))


def write_tables(tables: dict[str, pd.DataFrame]) -> None:
    for name, df in tables.items():
        path = CONSOLIDATED_CSV_FILES[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, lineterminator="\n")


def write_figures(tables: dict[str, pd.DataFrame], frames: dict[str, pd.DataFrame]) -> None:
    write_recall_by_scenario_figure(tables["scenario_recall_matrix"])
    write_robustness_figure(tables["robustness_comparison"])
    write_monthly_temporal_figure(frames["temporal_monthly_results"])


def write_recall_by_scenario_figure(matrix: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.8))
    x = np.arange(len(matrix))
    width = 0.2
    for offset, column in zip([-1.5, -0.5, 0.5, 1.5], ["Validation", "Test", "External", "Temporal"]):
        ax.bar(x + offset * width, matrix[column], width=width, label=column)
    ax.axhline(TARGET_RECALL, color="#333333", linestyle="--", linewidth=1.2, label="Recall 0.95")
    ax.set_ylabel("Recall")
    ax.set_xlabel("Modelo")
    ax.set_ylim(0.75, 1.01)
    ax.set_xticks(x)
    ax.set_xticklabels(matrix["Modelo"], rotation=25, ha="right")
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
    fig.tight_layout()
    fig.savefig(FIGURE_FILES["recall_by_scenario"], dpi=180)
    plt.close(fig)


def write_robustness_figure(robustness: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.4))
    labels = robustness["model"] + " " + robustness["representation"]
    x = np.arange(len(robustness))
    width = 0.34
    ax.bar(
        x - width / 2,
        robustness["source_original_recall"],
        width=width,
        label="Source original recall",
    )
    ax.bar(
        x + width / 2,
        robustness["worst_case_url_robust_recall"],
        width=width,
        label="Worst-case URL robust recall",
    )
    ax.set_ylabel("Recall")
    ax.set_xlabel("Modelo")
    ax.set_ylim(0.55, 1.01)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
    fig.tight_layout()
    fig.savefig(FIGURE_FILES["robustness"], dpi=180)
    plt.close(fig)


def write_monthly_temporal_figure(monthly_results: pd.DataFrame) -> None:
    tuned = filter_op(monthly_results, PRIMARY_OPERATING_POINT)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    months = sorted(tuned["year_month"].unique())
    for (model, representation), group in tuned.groupby(["model", "representation"]):
        ordered = group.set_index("year_month").loc[months]
        ax.plot(months, ordered["recall"], marker="o", linewidth=1.7, label=f"{model} {representation}")
    for partial_month in ["2025-08", "2026-08"]:
        if partial_month in months:
            ax.axvspan(
                months.index(partial_month) - 0.35,
                months.index(partial_month) + 0.35,
                color="#d9d9d9",
                alpha=0.35,
            )
    ax.axhline(TARGET_RECALL, color="#333333", linestyle="--", linewidth=1.1)
    ax.set_ylabel("Recall")
    ax.set_xlabel("Mes de verificacao")
    ax.set_ylim(0.76, 1.0)
    ax.set_xticks(range(len(months)))
    ax.set_xticklabels(months, rotation=35, ha="right")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
    fig.tight_layout()
    fig.savefig(FIGURE_FILES["monthly_temporal_recall"], dpi=180)
    plt.close(fig)


def build_manifest(
    source_fingerprints_before: dict[str, str],
    generated_files: dict[str, str],
    generated_fingerprints: dict[str, str],
    validation_errors: list[str],
) -> dict[str, Any]:
    return {
        "source_files": {name: str(path) for name, path in SOURCE_FILES.items()},
        "source_fingerprints": source_fingerprints_before,
        "generated_files": generated_files,
        "generated_fingerprints": generated_fingerprints,
        "models": [
            {"model": model, "representation": representation}
            for model, representation in EXPECTED_EXPERIMENTS
        ],
        "operating_point": PRIMARY_OPERATING_POINT,
        "validation_passed": not validation_errors,
        "validation_errors": validation_errors,
    }


def write_manifest(manifest: dict[str, Any]) -> None:
    CONSOLIDATION_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONSOLIDATION_MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)


def filter_op(df: pd.DataFrame, operating_point: str) -> pd.DataFrame:
    return df[df["operating_point"] == operating_point].copy()


def sort_model_rows(df: pd.DataFrame, extra: list[str] | None = None) -> pd.DataFrame:
    order = {
        pair: index for index, pair in enumerate(EXPECTED_EXPERIMENTS)
    }
    output = df.copy()
    output["_model_order"] = [
        order[(row["model"], row["representation"])] for _, row in output.iterrows()
    ]
    sort_columns = ["_model_order"]
    if extra:
        sort_columns.extend(extra)
    output = output.sort_values(sort_columns).drop(columns=["_model_order"])
    return output.reset_index(drop=True)


if __name__ == "__main__":
    manifest = consolidate_experimental_results()
    print(
        "consolidation: "
        f"generated_csvs={len(CONSOLIDATED_CSV_FILES)} "
        f"figures={len(FIGURE_FILES)} "
        f"validation_passed={manifest['validation_passed']}"
    )
