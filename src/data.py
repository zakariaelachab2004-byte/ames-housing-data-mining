import json
from datetime import datetime
from typing import Tuple

import pandas as pd
from sklearn.datasets import fetch_openml

from .config import OPENML_DATA_ID, RAW_DIR, TARGET_CANDIDATES, ensure_directories


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Keep OpenML names readable while making common Kaggle names compatible."""
    rename_map = {
        "SalePrice": "Sale_Price",
        "GrLivArea": "Gr_Liv_Area",
        "YearBuilt": "Year_Built",
        "YearRemodAdd": "Year_Remod_Add",
        "YrSold": "Yr_Sold",
        "TotalBsmtSF": "Total_Bsmt_SF",
        "1stFlrSF": "First_Flr_SF",
        "2ndFlrSF": "Second_Flr_SF",
        "GarageArea": "Garage_Area",
        "GarageCars": "Garage_Cars",
        "FullBath": "Full_Bath",
        "HalfBath": "Half_Bath",
        "BsmtFullBath": "Bsmt_Full_Bath",
        "BsmtHalfBath": "Bsmt_Half_Bath",
        "OpenPorchSF": "Open_Porch_SF",
        "EnclosedPorch": "Enclosed_Porch",
        "ScreenPorch": "Screen_Porch",
        "WoodDeckSF": "Wood_Deck_SF",
        "OverallQual": "Overall_Qual",
        "OverallCond": "Overall_Cond",
        "Neighborhood": "Neighborhood",
    }
    return df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})


def find_target(df: pd.DataFrame) -> str:
    for target in TARGET_CANDIDATES:
        if target in df.columns:
            return target
    raise ValueError(f"Cible introuvable. Colonnes attendues: {TARGET_CANDIDATES}")


def load_ames_housing() -> Tuple[pd.DataFrame, str]:
    ensure_directories()
    dataset = fetch_openml(data_id=OPENML_DATA_ID, as_frame=True, parser="auto")
    df = dataset.frame.copy()
    df = normalize_column_names(df)
    target = find_target(df)

    metadata = {
        "dataset": "Ames Housing Dataset",
        "source": "OpenML",
        "openml_data_id": OPENML_DATA_ID,
        "target": target,
        "downloaded_at": datetime.now().isoformat(timespec="seconds"),
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
    }
    (RAW_DIR / "source_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    df.to_csv(RAW_DIR / "ames_housing_openml.csv", index=False)
    return df, target


def load_local_or_openml() -> Tuple[pd.DataFrame, str]:
    csv_path = RAW_DIR / "ames_housing_openml.csv"
    if csv_path.exists():
        df = normalize_column_names(pd.read_csv(csv_path))
        return df, find_target(df)
    return load_ames_housing()
