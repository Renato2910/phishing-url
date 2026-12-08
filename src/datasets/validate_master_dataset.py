import json
from pathlib import Path

import pandas as pd

from src.config import MASTER_DATASET_PATH, DATA_REPORTS_DIR


REQUIRED_COLUMNS = {"url", "label", "source", "collected_at"}


def validate_master_dataset() -> None:
    """
    Valida o arquivo master_dataset.csv.

    Esta etapa garante que os datasets públicos foram carregados,
    limpos e padronizados corretamente antes da criação dos splits.
    """

    if not MASTER_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {MASTER_DATASET_PATH}. "
            "Execute primeiro: python -m src.data_loader"
        )

    df = pd.read_csv(MASTER_DATASET_PATH)

    print("\n=== VALIDAÇÃO DO MASTER DATASET ===")
    print(f"Arquivo: {MASTER_DATASET_PATH}")
    print(f"Linhas: {len(df)}")
    print(f"Colunas: {df.columns.tolist()}")

    _validate_required_columns(df)
    _normalize_types(df)

    report = {
        "file": str(MASTER_DATASET_PATH),
        "total_rows": int(len(df)),
        "columns": df.columns.tolist(),
        "missing_columns": sorted(list(REQUIRED_COLUMNS - set(df.columns))),
        "label_distribution": _value_counts_as_dict(df, "label"),
        "source_distribution": _value_counts_as_dict(df, "source"),
        "empty_url_count": int(df["url"].isna().sum() + (df["url"].astype(str).str.strip() == "").sum()),
        "duplicated_url_count": int(df.duplicated(subset=["url"]).sum()),
        "duplicated_url_label_count": int(df.duplicated(subset=["url", "label"]).sum()),
        "invalid_label_count": int((~df["label"].isin([0, 1])).sum()),
        "collected_at_valid_count": int(pd.to_datetime(df["collected_at"], errors="coerce").notna().sum()),
        "collected_at_missing_count": int(pd.to_datetime(df["collected_at"], errors="coerce").isna().sum()),
    }

    _print_report(report)
    _validate_phishtank(df)
    _save_report(report)

    print("\nValidação concluída.")


def _validate_required_columns(df: pd.DataFrame) -> None:
    """
    Verifica se o dataset possui as colunas obrigatórias.
    """
    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {missing}")


def _normalize_types(df: pd.DataFrame) -> None:
    """
    Garante tipos consistentes para validação.
    """
    df["url"] = df["url"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df["source"] = df["source"].astype(str).str.strip()
    df["collected_at"] = pd.to_datetime(df["collected_at"], errors="coerce")


def _value_counts_as_dict(df: pd.DataFrame, column: str) -> dict:
    """
    Retorna contagem de valores como dicionário serializável.
    """
    return {
        str(key): int(value)
        for key, value in df[column].value_counts(dropna=False).to_dict().items()
    }


def _validate_phishtank(df: pd.DataFrame) -> None:
    """
    Verifica regras específicas do PhishTank.

    Como o PhishTank é usado como phishing recente para teste temporal,
    espera-se que todos os registros dessa fonte tenham label = 1.
    """
    phishtank_df = df[df["source"].astype(str).str.contains("phishtank", case=False, na=False)]

    if phishtank_df.empty:
        print("\nAviso: nenhum registro do PhishTank foi encontrado no master_dataset.csv.")
        return

    invalid_phishtank_labels = phishtank_df[phishtank_df["label"] != 1]

    print("\n=== VALIDAÇÃO PHISHTANK ===")
    print(f"Registros PhishTank: {len(phishtank_df)}")
    print(f"Labels no PhishTank:")
    print(phishtank_df["label"].value_counts())

    valid_dates = pd.to_datetime(phishtank_df["collected_at"], errors="coerce").dropna()

    if not valid_dates.empty:
        print(f"Primeira data PhishTank: {valid_dates.min()}")
        print(f"Última data PhishTank: {valid_dates.max()}")
    else:
        print("Aviso: PhishTank não possui datas válidas em collected_at.")

    if not invalid_phishtank_labels.empty:
        raise ValueError(
            "Foram encontrados registros do PhishTank com label diferente de 1. "
            "Isso deve ser corrigido antes do split temporal."
        )


def _print_report(report: dict) -> None:
    """
    Mostra resumo no terminal.
    """
    print("\n=== RESUMO ===")
    print(f"Total de linhas: {report['total_rows']}")
    print(f"URLs vazias: {report['empty_url_count']}")
    print(f"URLs duplicadas: {report['duplicated_url_count']}")
    print(f"Pares url+label duplicados: {report['duplicated_url_label_count']}")
    print(f"Labels inválidos: {report['invalid_label_count']}")

    print("\nDistribuição por label:")
    for label, count in report["label_distribution"].items():
        print(f"  {label}: {count}")

    print("\nDistribuição por source:")
    for source, count in report["source_distribution"].items():
        print(f"  {source}: {count}")

    print("\nDatas:")
    print(f"  collected_at válidas: {report['collected_at_valid_count']}")
    print(f"  collected_at ausentes/inválidas: {report['collected_at_missing_count']}")


def _save_report(report: dict) -> None:
    """
    Salva relatório de validação em reports/data/.
    """
    DATA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = DATA_REPORTS_DIR / "master_dataset_validation.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print(f"\nRelatório salvo em: {output_path}")


if __name__ == "__main__":
    validate_master_dataset()