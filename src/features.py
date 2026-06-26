from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


QUAL_MAP = {
    "None": 0,
    "No_Basement": 0,
    "No_Fireplace": 0,
    "No_Garage": 0,
    "No_Pool": 0,

    "Po": 1,
    "Poor": 1,

    "Fa": 2,
    "Fair": 2,

    "TA": 3,
    "Typical": 3,
    "Average": 3,
    "Average/Typical": 3,
    "Typical/Average": 3,

    "Gd": 4,
    "Good": 4,

    "Ex": 5,
    "Excellent": 5,
}


OVERALL_MAP = {
    "Very_Poor": 1,
    "Poor": 2,
    "Fair": 3,
    "Below_Average": 4,
    "Average": 5,
    "Above_Average": 6,
    "Good": 7,
    "Very_Good": 8,
    "Excellent": 9,
    "Very_Excellent": 10,
}


ORDINAL_MAPPINGS: Dict[str, Dict[str, int]] = {
    "Overall_Qual": OVERALL_MAP,
    "Overall_Cond": OVERALL_MAP,

    "Exter_Qual": QUAL_MAP,
    "Exter_Cond": QUAL_MAP,
    "Bsmt_Qual": QUAL_MAP,
    "Bsmt_Cond": QUAL_MAP,
    "Heating_QC": QUAL_MAP,
    "Kitchen_Qual": QUAL_MAP,
    "Fireplace_Qu": QUAL_MAP,
    "Garage_Qual": QUAL_MAP,
    "Garage_Cond": QUAL_MAP,
    "Pool_QC": QUAL_MAP,

    "Lot_Shape": {
        "IR3": 1,
        "IR2": 2,
        "IR1": 3,
        "Reg": 4,
        "Irregular": 1,
        "Moderately_Irregular": 2,
        "Slightly_Irregular": 3,
        "Regular": 4,
    },

    "Land_Slope": {
        "Sev": 1,
        "Mod": 2,
        "Gtl": 3,
        "Severe": 1,
        "Moderate": 2,
        "Gentle": 3,
    },

    "Paved_Drive": {
        "N": 0,
        "P": 1,
        "Y": 2,
        "Dirt_Gravel": 0,
        "Partial_Pavement": 1,
        "Paved": 2,
    },

    "Central_Air": {
        "N": 0,
        "Y": 1,
        "No": 0,
        "Yes": 1,
    },

    "Bsmt_Exposure": {
        "None": 0,
        "No_Basement": 0,
        "No": 1,
        "Mn": 2,
        "Av": 3,
        "Gd": 4,
        "Minimum_Exposure": 2,
        "Average_Exposure": 3,
        "Good_Exposure": 4,
    },

    "BsmtFin_Type_1": {
        "None": 0,
        "No_Basement": 0,
        "Unf": 1,
        "LwQ": 2,
        "Rec": 3,
        "BLQ": 4,
        "ALQ": 5,
        "GLQ": 6,
        "Unfinished": 1,
        "Low_Quality": 2,
        "Rec_Living": 3,
        "Below_Average_Living": 4,
        "Average_Living": 5,
        "Good_Living": 6,
    },

    "BsmtFin_Type_2": {
        "None": 0,
        "No_Basement": 0,
        "Unf": 1,
        "LwQ": 2,
        "Rec": 3,
        "BLQ": 4,
        "ALQ": 5,
        "GLQ": 6,
        "Unfinished": 1,
        "Low_Quality": 2,
        "Rec_Living": 3,
        "Below_Average_Living": 4,
        "Average_Living": 5,
        "Good_Living": 6,
    },

    "Garage_Finish": {
        "None": 0,
        "No_Garage": 0,
        "Unf": 1,
        "RFn": 2,
        "Fin": 3,
        "Unfinished": 1,
        "Rough_Finished": 2,
        "Finished": 3,
    },

    "Functional": {
        "Sal": 1,
        "Sev": 2,
        "Maj2": 3,
        "Maj1": 4,
        "Mod": 5,
        "Min2": 6,
        "Min1": 7,
        "Typ": 8,
        "Salvage_only": 1,
        "Severely_Damaged": 2,
        "Major_Deductions_2": 3,
        "Major_Deductions_1": 4,
        "Moderate_Deductions": 5,
        "Minor_Deductions_2": 6,
        "Minor_Deductions_1": 7,
        "Typical_Functionality": 8,
    },

    "Utilities": {
        "ELO": 1,
        "NoSeWa": 2,
        "NoSewr": 3,
        "AllPub": 4,
        "Electricity_Only": 1,
        "No_Sewer_Water": 2,
        "No_Sewer": 3,
        "All_Public": 4,
    },
}


NONE_LOGICAL_COLUMNS = {
    "Alley",
    "Bsmt_Qual",
    "Bsmt_Cond",
    "Bsmt_Exposure",
    "BsmtFin_Type_1",
    "BsmtFin_Type_2",
    "Fireplace_Qu",
    "Garage_Type",
    "Garage_Finish",
    "Garage_Qual",
    "Garage_Cond",
    "Pool_QC",
    "Fence",
    "Misc_Feature",
    "Mas_Vnr_Type",
}


ZERO_LOGICAL_COLUMNS = {
    "Garage_Cars",
    "Garage_Area",
    "Garage_Yr_Blt",
    "Total_Bsmt_SF",
    "Bsmt_Full_Bath",
    "Bsmt_Half_Bath",
    "BsmtFin_SF_1",
    "BsmtFin_SF_2",
    "Bsmt_Unf_SF",
    "Mas_Vnr_Area",
}


@dataclass
class VariableDictionary:
    surface: List[str]
    quality: List[str]
    year: List[str]
    neighborhood: List[str]
    garage: List[str]
    basement: List[str]
    general_condition: List[str]

    def to_frame(self) -> pd.DataFrame:
        rows = []

        for group, columns in self.__dict__.items():
            for column in columns:
                rows.append(
                    {
                        "groupe": group,
                        "variable": column,
                    }
                )

        return pd.DataFrame(rows)


def existing(columns: Iterable[str], df: pd.DataFrame) -> List[str]:
    return [col for col in columns if col in df.columns]


def build_variable_dictionary(df: pd.DataFrame) -> VariableDictionary:
    return VariableDictionary(
        surface=existing(
            [
                "Lot_Area",
                "Gr_Liv_Area",
                "Total_Bsmt_SF",
                "First_Flr_SF",
                "Second_Flr_SF",
                "Garage_Area",
                "Wood_Deck_SF",
                "Open_Porch_SF",
            ],
            df,
        ),

        quality=existing(
            [
                "Overall_Qual",
                "Exter_Qual",
                "Kitchen_Qual",
                "Bsmt_Qual",
                "Garage_Qual",
                "Fireplace_Qu",
            ],
            df,
        ),

        year=existing(
            [
                "Year_Built",
                "Year_Remod_Add",
                "Garage_Yr_Blt",
                "Year_Sold",
                "Yr_Sold",
            ],
            df,
        ),

        neighborhood=existing(
            [
                "Neighborhood",
                "MS_Zoning",
                "Condition_1",
                "Condition_2",
            ],
            df,
        ),

        garage=existing(
            [
                "Garage_Type",
                "Garage_Finish",
                "Garage_Cars",
                "Garage_Area",
                "Garage_Qual",
            ],
            df,
        ),

        basement=existing(
            [
                "Bsmt_Qual",
                "Bsmt_Cond",
                "Bsmt_Exposure",
                "Total_Bsmt_SF",
                "Bsmt_Full_Bath",
                "Bsmt_Half_Bath",
            ],
            df,
        ),

        general_condition=existing(
            [
                "Overall_Cond",
                "Exter_Cond",
                "Functional",
                "Heating_QC",
            ],
            df,
        ),
    )


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    for col in NONE_LOGICAL_COLUMNS.intersection(result.columns):
        result[col] = result[col].fillna("None")

    for col in ZERO_LOGICAL_COLUMNS.intersection(result.columns):
        result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0)

    return result


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    def numeric(col: str) -> pd.Series:
        if col not in result.columns:
            return pd.Series(0, index=result.index, dtype=float)

        return pd.to_numeric(result[col], errors="coerce").fillna(0)

    # Le dataset peut contenir Year_Sold ou Yr_Sold selon la source.
    sale_year_col = "Year_Sold" if "Year_Sold" in result.columns else "Yr_Sold"

    result["age_house"] = (
        numeric(sale_year_col) - numeric("Year_Built")
    ).clip(lower=0)

    result["age_remod"] = (
        numeric(sale_year_col) - numeric("Year_Remod_Add")
    ).clip(lower=0)

    result["total_bathrooms"] = (
        numeric("Full_Bath")
        + 0.5 * numeric("Half_Bath")
        + numeric("Bsmt_Full_Bath")
        + 0.5 * numeric("Bsmt_Half_Bath")
    )

    result["total_porch_area"] = (
        numeric("Open_Porch_SF")
        + numeric("Enclosed_Porch")
        + numeric("Screen_Porch")
        + numeric("Wood_Deck_SF")
    )

    result["total_sf"] = (
        numeric("Total_Bsmt_SF")
        + numeric("First_Flr_SF")
        + numeric("Second_Flr_SF")
    )

    result["has_garage"] = (numeric("Garage_Area") > 0).astype(int)

    result["has_basement"] = (numeric("Total_Bsmt_SF") > 0).astype(int)

    result["quality_condition_score"] = (
        numeric("Overall_Qual") * numeric("Overall_Cond")
    )

    return result


class AmesFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = clean_missing_values(pd.DataFrame(X).copy())

        # 1. Encoder les variables ordinales avant de créer les variables dérivées.
        for col, mapping in ORDINAL_MAPPINGS.items():
            if col in result.columns:
                mapped = result[col].map(mapping)

                # Si le mapping reconnaît au moins une valeur,
                # on garde l'encodage ordinal.
                # Sinon, on laisse la variable comme catégorielle
                # pour éviter une colonne entièrement NaN.
                if mapped.notna().sum() > 0:
                    result[col] = mapped.astype(float)

        # 2. Créer les variables dérivées après l'encodage ordinal.
        result = add_derived_features(result)

        return result


def detect_major_outliers(df: pd.DataFrame, target: str) -> pd.DataFrame:
    result = df.copy()

    sale_price = pd.to_numeric(result[target], errors="coerce")

    living_area = pd.to_numeric(
        result.get("Gr_Liv_Area", pd.Series(np.nan, index=result.index)),
        errors="coerce",
    )

    result["is_major_outlier"] = (living_area > 4000) & (sale_price < 300000)

    return result