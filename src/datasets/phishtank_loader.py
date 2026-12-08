import pandas as pd

from src.config import PHISHTANK_RAW_DIR
from src.datasets.preprocessing import clean_standard_dataset


def load_phishtank(filename: str = "phishtank.csv") -> pd.DataFrame:
    """
    Carrega URLs do PhishTank salvas localmente.

    Uso no projeto:
    - Teste temporal com phishing recente.
    - Não deve ser usado sozinho para treino, pois normalmente contém apenas phishing.
    - Ideal para avaliar se o modelo detecta URLs novas.

    Colunas esperadas no CSV do PhishTank:
    - phish_id
    - url
    - phish_detail_url
    - submission_time
    - verified
    - verification_time
    - online
    - target

    Segurança:
    - Não acesse as URLs.
    - Use apenas o texto da URL para classificação.
    """
    path = PHISHTANK_RAW_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}. "
            f"Salve o CSV do PhishTank em data/raw/phishtank/"
        )

    df_raw = pd.read_csv(path)

    url_col = _find_column(df_raw, ["url", "URL", "phish_detail_url"])

    # O PhishTank pode conter URLs que já saíram do ar.
    # Para teste temporal, preferimos registros verificados e ainda online,
    # quando essas colunas estiverem disponíveis.
    df_raw = _filter_verified_online(df_raw)

    df = pd.DataFrame()
    df["url"] = df_raw[url_col]
    df["label"] = 1
    df["source"] = "phishtank"

    if "submission_time" in df_raw.columns:
        df["collected_at"] = df_raw["submission_time"]
    elif "verification_time" in df_raw.columns:
        df["collected_at"] = df_raw["verification_time"]
    else:
        df["collected_at"] = pd.NaT

    return clean_standard_dataset(df)


def _filter_verified_online(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filtra registros confirmados e online, se as colunas existirem.

    Isso deixa o conjunto temporal mais confiável:
    - verified=yes indica que a URL foi verificada como phishing;
    - online=yes indica que a URL ainda estava ativa na coleta.
    """
    filtered_df = df.copy()

    if "verified" in filtered_df.columns:
        filtered_df = filtered_df[
            filtered_df["verified"].astype(str).str.lower().str.strip().isin(
                ["yes", "true", "1"]
            )
        ]

    if "online" in filtered_df.columns:
        filtered_df = filtered_df[
            filtered_df["online"].astype(str).str.lower().str.strip().isin(
                ["yes", "true", "1"]
            )
        ]

    return filtered_df.reset_index(drop=True)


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