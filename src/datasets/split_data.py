from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    EXTERNAL_DATA_PATH,
    LEGITPHISH_CLEAN_PATH,
    PHISHTANK_CLEAN_PATH,
    PHRESHPHISH_CLEAN_PATH,
    RANDOM_STATE,
    SPLITS_DATA_DIR,
    TEMPORAL_DATA_PATH,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
)


REQUIRED_COLUMNS = {"url", "label", "source", "collected_at"}
PHRESHPHISH_TRAIN_SOURCE = "phreshphish_train"
PHRESHPHISH_TEST_SOURCE = "phreshphish_test"
VALIDATION_RATIO = 0.2


@dataclass(frozen=True)
class ExperimentalSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    external_legitphish: pd.DataFrame
    temporal_phishtank: pd.DataFrame


def load_processed_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Carrega apenas os CSVs processados especificos de cada dataset.

    O master_dataset.csv nao e usado nesta etapa porque mistura fontes com
    papeis experimentais diferentes.
    """
    phreshphish_df = _read_standard_dataset(PHRESHPHISH_CLEAN_PATH, "PhreshPhish")
    legitphish_df = _read_standard_dataset(LEGITPHISH_CLEAN_PATH, "LegitPhish")
    phishtank_df = _read_standard_dataset(PHISHTANK_CLEAN_PATH, "PhishTank")

    return phreshphish_df, legitphish_df, phishtank_df


def split_phreshphish(phreshphish_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Divide somente o source phreshphish_train em treino e validacao.

    O source phreshphish_test e preservado integralmente como teste interno.
    """
    train_source_df = phreshphish_df[
        phreshphish_df["source"] == PHRESHPHISH_TRAIN_SOURCE
    ].copy()
    test_df = phreshphish_df[
        phreshphish_df["source"] == PHRESHPHISH_TEST_SOURCE
    ].copy()

    if train_source_df.empty:
        raise ValueError(f"Nenhum registro com source={PHRESHPHISH_TRAIN_SOURCE}.")

    if test_df.empty:
        raise ValueError(f"Nenhum registro com source={PHRESHPHISH_TEST_SOURCE}.")

    _validate_both_classes(train_source_df, "PhreshPhish train original")

    train_df, validation_df = train_test_split(
        train_source_df,
        test_size=VALIDATION_RATIO,
        random_state=RANDOM_STATE,
        stratify=train_source_df["label"],
        shuffle=True,
    )

    train_df = train_df.reset_index(drop=True)
    validation_df = validation_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    _validate_both_classes(train_df, "treino")
    _validate_both_classes(validation_df, "validacao")

    return train_df, validation_df, test_df


def remove_external_overlaps(
    external_df: pd.DataFrame,
    internal_dfs: list[pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove da copia externa qualquer URL presente nos splits internos.

    A comparacao usa apenas strip(), sem converter a URL para minusculas.
    """
    internal_urls = _combined_url_keys(internal_dfs)
    external_keys = _url_keys(external_df)
    overlap_mask = external_keys.isin(internal_urls)

    overlaps_df = external_df.loc[overlap_mask].copy().reset_index(drop=True)
    filtered_df = external_df.loc[~overlap_mask].copy().reset_index(drop=True)

    return filtered_df, overlaps_df


def save_experimental_splits(splits: ExperimentalSplits) -> None:
    """
    Cria data/processed/splits e salva os cinco conjuntos experimentais.
    """
    SPLITS_DATA_DIR.mkdir(parents=True, exist_ok=True)

    splits.train.to_csv(TRAIN_DATA_PATH, index=False)
    splits.validation.to_csv(VALIDATION_DATA_PATH, index=False)
    splits.test.to_csv(TEST_DATA_PATH, index=False)
    splits.external_legitphish.to_csv(EXTERNAL_DATA_PATH, index=False)
    splits.temporal_phishtank.to_csv(TEMPORAL_DATA_PATH, index=False)


def prepare_experimental_splits() -> ExperimentalSplits:
    """
    Executa a separacao experimental completa da Etapa 1.
    """
    phreshphish_df, legitphish_df, phishtank_df = load_processed_datasets()
    train_df, validation_df, test_df = split_phreshphish(phreshphish_df)

    internal_dfs = [train_df, validation_df, test_df]

    external_df, legit_overlaps = remove_external_overlaps(
        legitphish_df,
        internal_dfs,
    )
    temporal_df, phishtank_overlaps = remove_external_overlaps(
        phishtank_df,
        internal_dfs,
    )

    splits = ExperimentalSplits(
        train=train_df,
        validation=validation_df,
        test=test_df,
        external_legitphish=external_df,
        temporal_phishtank=temporal_df,
    )
    save_experimental_splits(splits)

    print("Splits experimentais gerados com sucesso.")
    print(f"Treino: {TRAIN_DATA_PATH} ({len(train_df)} registros)")
    print(f"Validacao: {VALIDATION_DATA_PATH} ({len(validation_df)} registros)")
    print(f"Teste: {TEST_DATA_PATH} ({len(test_df)} registros)")
    print(
        f"LegitPhish externo: {EXTERNAL_DATA_PATH} "
        f"({len(external_df)} registros; {len(legit_overlaps)} sobreposicoes removidas)"
    )
    print(
        f"PhishTank temporal: {TEMPORAL_DATA_PATH} "
        f"({len(temporal_df)} registros; {len(phishtank_overlaps)} sobreposicoes removidas)"
    )

    return splits


def _read_standard_dataset(path, dataset_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de entrada ausente para {dataset_name}: {path}")

    df = pd.read_csv(path)
    _validate_standard_dataset(df, dataset_name)
    return _normalize_standard_dataset(df)


def _validate_standard_dataset(df: pd.DataFrame, dataset_name: str) -> None:
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"{dataset_name} nao contem colunas obrigatorias: {sorted(missing_columns)}"
        )

    if df["url"].isna().any():
        raise ValueError(f"{dataset_name} contem URLs ausentes.")

    empty_url_count = int((df["url"].astype(str).str.strip() == "").sum())
    if empty_url_count:
        raise ValueError(f"{dataset_name} contem {empty_url_count} URLs vazias.")

    numeric_labels = pd.to_numeric(df["label"], errors="coerce")
    if numeric_labels.isna().any():
        raise ValueError(f"{dataset_name} contem rotulos nao numericos.")

    invalid_labels = sorted(numeric_labels[~numeric_labels.isin([0, 1])].unique().tolist())
    if invalid_labels:
        raise ValueError(f"{dataset_name} contem rotulos invalidos: {invalid_labels}")


def _normalize_standard_dataset(df: pd.DataFrame) -> pd.DataFrame:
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


def _validate_both_classes(df: pd.DataFrame, dataset_name: str) -> None:
    labels = set(df["label"].astype(int).unique())
    if labels != {0, 1}:
        raise ValueError(
            f"{dataset_name} precisa conter as duas classes 0 e 1. "
            f"Classes encontradas: {sorted(labels)}"
        )


def _url_keys(df: pd.DataFrame) -> pd.Series:
    return df["url"].astype(str).str.strip()


def _combined_url_keys(dfs: list[pd.DataFrame]) -> set[str]:
    urls: set[str] = set()
    for df in dfs:
        urls.update(_url_keys(df).tolist())
    return urls


if __name__ == "__main__":
    prepare_experimental_splits()
