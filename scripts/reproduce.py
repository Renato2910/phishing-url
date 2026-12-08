"""Executa o protocolo histórico em um diretório novo, com insumos locais."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_INPUTS = (
    "data/processed/temporal/phishtank_temporal_final.csv",
    "reports/data/temporal_snapshot_manifest.json",
)
FULL_INPUTS = (
    "data/processed/phreshphish_clean.csv",
    "data/raw/legitphish/legitphish.csv",
    "data/raw/phishtank/phishtank.csv",
    *SNAPSHOT_INPUTS,
)
FROZEN_INPUTS = (
    "data/processed/splits",
    "data/processed/features",
    "models",
    "reports/metrics/model_results.csv",
    "reports/metrics/thresholds/threshold_selection.csv",
    "reports/metrics/thresholds/frozen_thresholds.json",
    *SNAPSHOT_INPUTS,
)
TRAINING_STAGES = (
    "data_loader",
    "validate_master_dataset",
    "split_data",
    "validate_splits",
    "generate_lexical_features",
    "validate_lexical_features",
    "generate_tfidf_features",
    "validate_tfidf_features",
    "train_logistic_baselines",
    "train_linear_svm_baselines",
    "train_random_forest_baseline",
    "train_xgboost_baseline",
    "select_recall_thresholds",
)
EVALUATION_STAGES = (
    ("evaluate_official_test",),
    ("evaluate_external_legitphish",),
    ("evaluate_robustness", "--regenerate"),
    ("prepare_temporal_recent_dataset",),
    ("generate_temporal_features",),
    ("evaluate_temporal_generalization",),
    ("consolidate_experimental_results",),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("full", "frozen"))
    parser.add_argument("--source", type=Path, required=True, help="Raiz dos insumos históricos.")
    parser.add_argument("--output", type=Path, required=True, help="Diretório novo para a execução.")
    arguments = parser.parse_args()
    source = arguments.source.resolve()
    output = arguments.output.resolve()
    protected = ("data", "models", "reports", "src", "tests", "scripts", "docs", ".git")
    for root in (PROJECT_ROOT, source):
        if output == root or any(output.is_relative_to(root / name) for name in protected):
            parser.error("Escolha um diretório fora das árvores de insumos, código e resultados originais.")
    inputs = FULL_INPUTS if arguments.mode == "full" else FROZEN_INPUTS
    missing = [name for name in inputs if not (source / name).exists()]
    if missing:
        parser.error(f"Insumos históricos ausentes: {', '.join(missing)}")

    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(PROJECT_ROOT / "src", output / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for name in inputs:
        origin = source / name
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if origin.is_dir():
            shutil.copytree(origin, destination)
        else:
            shutil.copy2(origin, destination)

    environment = dict(os.environ, MPLBACKEND="Agg", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    stages = EVALUATION_STAGES
    if arguments.mode == "full":
        stages = (*((name,) for name in TRAINING_STAGES), *stages)
    for module, *flags in stages:
        print(f"Executando src.{module} {' '.join(flags)}", flush=True)
        subprocess.run(
            [sys.executable, "-B", "-m", f"src.{module}", *flags],
            cwd=output,
            env=environment,
            check=True,
        )


if __name__ == "__main__":
    main()
