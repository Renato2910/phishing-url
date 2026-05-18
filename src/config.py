from pathlib import Path

# Caminho raiz do projeto
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Pastas principais
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ROBUST_DATA_DIR = DATA_DIR / "robust"

REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_REPORTS_DIR = REPORTS_DIR / "data"

# Datasets brutos
PHRESHPHISH_RAW_DIR = RAW_DATA_DIR / "phreshphish"
LEGITPHISH_RAW_DIR = RAW_DATA_DIR / "legitphish"
PHISHTANK_RAW_DIR = RAW_DATA_DIR / "phishtank"
OPENPHISH_RAW_DIR = RAW_DATA_DIR / "openphish"

# Arquivos processados
PHRESHPHISH_CLEAN_PATH = PROCESSED_DATA_DIR / "phreshphish_clean.csv"
LEGITPHISH_CLEAN_PATH = PROCESSED_DATA_DIR / "legitphish_clean.csv"
PHISHTANK_CLEAN_PATH = PROCESSED_DATA_DIR / "phishtank_clean.csv"

MASTER_DATASET_PATH = PROCESSED_DATA_DIR / "master_dataset.csv"

# Semente para reprodutibilidade
RANDOM_STATE = 42