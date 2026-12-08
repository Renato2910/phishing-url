import json
import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    DATA_REPORTS_DIR,
    PHRESHPHISH_CLEAN_PATH,
    LEGITPHISH_CLEAN_PATH,
    PHISHTANK_CLEAN_PATH,
    MASTER_DATASET_PATH,
)

from src.datasets.preprocessing import summarize_dataset

from src.datasets.phreshphish_loader import load_phreshphish
from src.datasets.legitphish_loader import load_legitphish
from src.datasets.phishtank_loader import load_phishtank


def load_or_create_dataset(clean_path, dataset_name, loader_function):
    """
    Carrega um dataset já processado se o CSV limpo existir.
    Caso contrário, executa o loader original, salva o CSV limpo e gera relatório.

    Isso evita baixar/processar novamente datasets que já foram preparados.
    """
    if clean_path.exists():
        print(f"{dataset_name} já processado. Carregando CSV existente...")
        df = pd.read_csv(clean_path)

        if "collected_at" in df.columns:
            df["collected_at"] = pd.to_datetime(df["collected_at"], errors="coerce")

        return df

    print(f"Carregando {dataset_name}...")
    df = loader_function()

    df.to_csv(clean_path, index=False)
    _save_dataset_report(df, dataset_name)

    return df


def prepare_all_datasets(
    use_phreshphish: bool = True,
    use_legitphish: bool = True,
    use_phishtank: bool = False,
) -> pd.DataFrame:
    """
    Carrega, limpa e padroniza todos os datasets configurados.

    Regra:
    - Se o CSV limpo já existir em data/processed/, ele é reutilizado.
    - Se não existir, o dataset é carregado/processado pelo loader específico.

    Recomendação de uso:
    - PhreshPhish: treino/teste principal.
    - LegitPhish: validação externa.
    - PhishTank: teste temporal com phishing recente.
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    DATA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    datasets = []

    if use_phreshphish:
        phresh_df = load_or_create_dataset(
            clean_path=PHRESHPHISH_CLEAN_PATH,
            dataset_name="phreshphish",
            loader_function=lambda: pd.concat(
                [
                    load_phreshphish(split="train", limit=20000),
                    load_phreshphish(split="test", limit=5000),
                ],
                ignore_index=True,
            ),
        )

        datasets.append(phresh_df)

    if use_legitphish:
        legit_df = load_or_create_dataset(
            clean_path=LEGITPHISH_CLEAN_PATH,
            dataset_name="legitphish",
            loader_function=load_legitphish,
        )

        datasets.append(legit_df)

    if use_phishtank:
        phishtank_df = load_or_create_dataset(
            clean_path=PHISHTANK_CLEAN_PATH,
            dataset_name="phishtank",
            loader_function=load_phishtank,
        )

        datasets.append(phishtank_df)

    if not datasets:
        raise ValueError("Nenhum dataset foi selecionado.")

    master_df = pd.concat(datasets, ignore_index=True)

    # Garante tipos consistentes no dataset final.
    master_df["url"] = master_df["url"].astype(str)
    master_df["label"] = master_df["label"].astype(int)
    master_df["source"] = master_df["source"].astype(str)
    master_df["collected_at"] = pd.to_datetime(
        master_df["collected_at"],
        errors="coerce"
    )

    master_df = master_df.drop_duplicates(subset=["url", "label"])
    master_df = master_df.reset_index(drop=True)

    master_df.to_csv(MASTER_DATASET_PATH, index=False)
    _save_dataset_report(master_df, "master_dataset")

    print(f"Dataset final salvo em: {MASTER_DATASET_PATH}")
    print(f"Total de registros: {len(master_df)}")

    return master_df


def _save_dataset_report(df: pd.DataFrame, dataset_name: str) -> None:
    """
    Salva um relatório JSON simples com a distribuição do dataset.

    Esse relatório ajuda a documentar:
    - quantidade total de URLs;
    - quantidade de phishing;
    - quantidade de legítimas;
    - origem dos dados;
    - período temporal, quando disponível.
    """
    report = summarize_dataset(df, dataset_name)

    output_path = DATA_REPORTS_DIR / f"{dataset_name}_summary.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print(f"Relatório salvo em: {output_path}")


if __name__ == "__main__":
    prepare_all_datasets(
        use_phreshphish=True,
        use_legitphish=True,
        use_phishtank=True,
    )
