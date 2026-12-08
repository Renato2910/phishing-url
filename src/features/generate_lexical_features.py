from __future__ import annotations

import pandas as pd

from src.config import (
    EXTERNAL_DATA_PATH,
    EXTERNAL_LEXICAL_FEATURES_PATH,
    LEXICAL_FEATURES_DATA_DIR,
    TEMPORAL_DATA_PATH,
    TEMPORAL_LEXICAL_FEATURES_PATH,
    TEST_DATA_PATH,
    TEST_LEXICAL_FEATURES_PATH,
    TRAIN_DATA_PATH,
    TRAIN_LEXICAL_FEATURES_PATH,
    VALIDATION_DATA_PATH,
    VALIDATION_LEXICAL_FEATURES_PATH,
)
from src.features.lexical_features import LEXICAL_FEATURE_NAMES, extract_lexical_features


METADATA_COLUMNS = ["url", "label", "source", "collected_at"]

SPLIT_TO_FEATURE_PATHS = {
    "train": (TRAIN_DATA_PATH, TRAIN_LEXICAL_FEATURES_PATH),
    "validation": (VALIDATION_DATA_PATH, VALIDATION_LEXICAL_FEATURES_PATH),
    "test": (TEST_DATA_PATH, TEST_LEXICAL_FEATURES_PATH),
    "external_legitphish": (EXTERNAL_DATA_PATH, EXTERNAL_LEXICAL_FEATURES_PATH),
    "temporal_phishtank": (TEMPORAL_DATA_PATH, TEMPORAL_LEXICAL_FEATURES_PATH),
}


def generate_lexical_features_for_all_splits() -> None:
    """
    Generates lexical feature CSVs for all experimental splits.
    """
    LEXICAL_FEATURES_DATA_DIR.mkdir(parents=True, exist_ok=True)

    for dataset_name, (input_path, output_path) in SPLIT_TO_FEATURE_PATHS.items():
        feature_df = generate_lexical_features_for_split(dataset_name, input_path)
        feature_df.to_csv(output_path, index=False)
        print(
            f"{dataset_name}: {len(feature_df)} linhas salvas em {output_path}"
        )


def generate_lexical_features_for_split(dataset_name: str, input_path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Split ausente para {dataset_name}: {input_path}")

    split_df = pd.read_csv(input_path)
    _validate_split_schema(split_df, dataset_name)

    feature_rows = []
    for index, url in split_df["url"].items():
        try:
            feature_rows.append(extract_lexical_features(url))
        except ValueError as exc:
            raise ValueError(
                f"Falha ao processar URL no conjunto={dataset_name}, "
                f"indice={index}, url={url!r}, motivo={exc}"
            ) from exc

    feature_df = pd.DataFrame(feature_rows, columns=LEXICAL_FEATURE_NAMES)
    return pd.concat(
        [
            split_df[METADATA_COLUMNS].reset_index(drop=True),
            feature_df.reset_index(drop=True),
        ],
        axis=1,
    )


def _validate_split_schema(df: pd.DataFrame, dataset_name: str) -> None:
    missing_columns = set(METADATA_COLUMNS) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"{dataset_name} nao contem colunas obrigatorias: {sorted(missing_columns)}"
        )

    if df["url"].isna().any():
        missing_count = int(df["url"].isna().sum())
        raise ValueError(f"{dataset_name} contem {missing_count} URLs ausentes.")

    empty_url_count = int((df["url"].astype(str).str.strip() == "").sum())
    if empty_url_count:
        raise ValueError(
            f"{dataset_name} contem {empty_url_count} URLs vazias apos strip()."
        )


if __name__ == "__main__":
    generate_lexical_features_for_all_splits()
