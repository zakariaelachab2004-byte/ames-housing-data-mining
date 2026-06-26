from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
MODELS_DIR = PROJECT_ROOT / "models"

OPENML_DATA_ID = 41211
TARGET_CANDIDATES = ("Sale_Price", "SalePrice")
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5


def ensure_directories() -> None:
    for path in (RAW_DIR, PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)
