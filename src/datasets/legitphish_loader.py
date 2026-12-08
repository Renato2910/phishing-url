import pandas as pd

from src.config import LEGITPHISH_RAW_DIR
from src.datasets.preprocessing import clean_standard_dataset


def load_legitphish(filename: str = "legitphish.csv") -> pd.DataFrame:
    """
    Carrega o LegitPhish.

    Uso no projeto:
    - Validação externa.
    - Teste para verificar se o modelo generaliza fora do dataset principal.

    Labels do projeto:
    - 1 = phishing
    - 0 = legítima

    Observação:
    No LegitPhish, a coluna de classe pode vir como ClassLabel.
    """
    path = LEGITPHISH_RAW_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}. "
            f"Coloque o CSV do LegitPhish em data/raw/legitphish/"
        )

    df_raw = pd.read_csv(path)

    url_col = _find_column(
        df_raw,
        ["url", "URL", "Url"]
    )

    label_col = _find_column(
        df_raw,
        ["label", "Label", "class", "Class", "status", "type", "ClassLabel"]
    )

    # Mantém apenas URL e label do arquivo original.
    # Linhas sem URL ou sem label são removidas antes da normalização.
    df_raw = df_raw[[url_col, label_col]].copy()
    df_raw = df_raw.dropna(subset=[url_col, label_col])

    df = pd.DataFrame()
    df["url"] = df_raw[url_col]
    df["label"] = df_raw[label_col].apply(_normalize_label)
    df["source"] = "legitphish"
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
    Normaliza labels do LegitPhish para o padrão do projeto.

    Padrão do projeto:
    - 1 = phishing
    - 0 = legítima

    No LegitPhish:
    - 0 ou 0.0 = phishing
    - 1 ou 1.0 = legítima
    """
    if pd.isna(value):
        raise ValueError("Label vazio encontrado no LegitPhish.")

    value_str = str(value).strip().lower()

    if value_str in {"phishing", "phish", "malicious", "bad"}:
        return 1

    if value_str in {"legitimate", "legit", "benign", "good"}:
        return 0

    try:
        numeric_value = float(value)

        if numeric_value == 0.0:
            return 1

        if numeric_value == 1.0:
            return 0

    except Exception:
        pass

    raise ValueError(f"Label desconhecido no LegitPhish: {value}")