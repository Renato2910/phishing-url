import pandas as pd
from datasets import load_dataset

from src.datasets.preprocessing import clean_standard_dataset


def load_phreshphish(split: str = "train", limit: int | None = 10000) -> pd.DataFrame:
    """
    Carrega o PhreshPhish usando streaming.

    Por que streaming?
    - O PhreshPhish é grande.
    - Sem streaming, o Hugging Face tenta gerar/cachear o dataset inteiro.
    - Isso pode lotar o disco, mesmo usando split='train[:20000]'.

    Uso no projeto:
    - Dataset principal para treino/teste inicial.
    - Usamos somente URL e label.
    - Ignoramos HTML para manter o TCC baseado apenas em URL.
    """
    dataset_stream = load_dataset(
        "phreshphish/phreshphish",
        split=split,
        streaming=True
    )

    rows = []

    for index, item in enumerate(dataset_stream):
        if limit is not None and index >= limit:
            break

        rows.append(item)

    if not rows:
        raise ValueError("Nenhum registro foi carregado do PhreshPhish.")

    df_raw = pd.DataFrame(rows)

    url_col = _find_column(
        df_raw,
        ["url", "URL", "page_url", "website", "link"]
    )

    label_col = _find_column(
        df_raw,
        ["label", "labels", "is_phishing", "phishing", "class", "target"]
    )

    df = pd.DataFrame()
    df["url"] = df_raw[url_col]
    df["label"] = df_raw[label_col].apply(_normalize_label)
    df["source"] = f"phreshphish_{split}"
    df["collected_at"] = pd.NaT

    return clean_standard_dataset(df)


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str:
    """
    Procura uma coluna pelo nome.
    Caso não encontre, mostra as colunas disponíveis para facilitar debug.
    """
    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        f"Nenhuma coluna encontrada entre {candidates}. "
        f"Colunas disponíveis: {df.columns.tolist()}"
    )


def _normalize_label(value) -> int:
    """
    Padroniza labels:
    1 = phishing
    0 = legítima
    """
    value_str = str(value).strip().lower()

    phishing_values = {
        "1",
        "phish",
        "phishing",
        "malicious",
        "true",
        "yes"
    }

    legitimate_values = {
        "0",
        "benign",
        "legitimate",
        "legit",
        "false",
        "no"
    }

    if value_str in phishing_values:
        return 1

    if value_str in legitimate_values:
        return 0

    try:
        return int(value)
    except Exception as exc:
        raise ValueError(f"Label desconhecido no PhreshPhish: {value}") from exc