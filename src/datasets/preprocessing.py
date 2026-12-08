import pandas as pd


def normalize_url(url: str) -> str:
    """
    Normaliza uma URL de forma simples.

    Mantemos a URL quase original porque o modelo baseado em caracteres
    precisa enxergar padrões como hífens, subdomínios, parâmetros e tokens.
    """
    if pd.isna(url):
        return ""

    return str(url).strip()


def clean_standard_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recebe um DataFrame já no formato padrão:
    url,label,source,collected_at

    Aplica limpeza básica:
    - remove URLs vazias;
    - remove labels inválidas;
    - remove duplicatas;
    - padroniza tipos.
    """
    required_columns = {"url", "label", "source", "collected_at"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {missing}")

    df = df.copy()

    df["url"] = df["url"].apply(normalize_url)
    df = df[df["url"] != ""]

    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["label"].isin([0, 1])]
    df["label"] = df["label"].astype(int)

    df["source"] = df["source"].astype(str)

    df["collected_at"] = pd.to_datetime(
        df["collected_at"],
        errors="coerce"
    )

    df = df.drop_duplicates(subset=["url", "label"])
    df = df.reset_index(drop=True)

    return df


def summarize_dataset(df: pd.DataFrame, dataset_name: str) -> dict:
    """
    Gera um resumo simples para salvar em relatório.

    A coluna collected_at pode misturar valores vazios, strings e datas.
    Por isso, convertemos tudo com pd.to_datetime antes de calcular mínimo/máximo.
    """
    collected_at = pd.to_datetime(
        df["collected_at"],
        errors="coerce"
    ) if "collected_at" in df.columns else pd.Series(dtype="datetime64[ns]")

    valid_dates = collected_at.dropna()

    min_collected_at = None
    max_collected_at = None

    if not valid_dates.empty:
        min_collected_at = str(valid_dates.min())
        max_collected_at = str(valid_dates.max())

    return {
        "dataset": dataset_name,
        "total_rows": int(len(df)),
        "phishing_rows": int((df["label"] == 1).sum()),
        "legitimate_rows": int((df["label"] == 0).sum()),
        "duplicated_urls": int(df.duplicated(subset=["url"]).sum()),
        "sources": sorted(df["source"].astype(str).unique().tolist()),
        "min_collected_at": min_collected_at,
        "max_collected_at": max_collected_at,
    }