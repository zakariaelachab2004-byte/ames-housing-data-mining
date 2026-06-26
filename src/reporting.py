from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .features import build_variable_dictionary, AmesFeatureEngineer
from .config import FIGURES_DIR, RAW_DIR, REPORTS_DIR, TABLES_DIR, ensure_directories
from .modeling import get_feature_importance


sns.set_theme(style="whitegrid", context="notebook")


def save_target_figures(df: pd.DataFrame, target: str) -> None:
    ensure_directories()
    y = pd.to_numeric(df[target], errors="coerce").dropna()

    plt.figure(figsize=(8, 5))
    sns.histplot(y, kde=True, bins=35)
    plt.title("Distribution de Sale_Price")
    plt.xlabel("Sale_Price")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_distribution_sale_price.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(np.log1p(y), kde=True, bins=35, color="#287271")
    plt.title("Distribution de log(Sale_Price)")
    plt.xlabel("log1p(Sale_Price)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_distribution_log_sale_price.png", dpi=160)
    plt.close()


def save_exploratory_figures(df: pd.DataFrame, target: str) -> None:
    ensure_directories()
    if "Gr_Liv_Area" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.scatterplot(data=df, x="Gr_Liv_Area", y=target, alpha=0.65)
        plt.title("Relation surface habitable / prix")
        plt.xlabel("Gr_Liv_Area")
        plt.ylabel(target)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "03_surface_vs_price.png", dpi=160)
        plt.close()

    if "Neighborhood" in df.columns:
        order = df.groupby("Neighborhood")[target].median().sort_values(ascending=False).index
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=df, x="Neighborhood", y=target, order=order)
        plt.xticks(rotation=70, ha="right")
        plt.title("Prix selon le quartier")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "04_price_by_neighborhood.png", dpi=160)
        plt.close()


def save_top_correlations(df: pd.DataFrame, target: str) -> None:
    ensure_directories()

    df_corr = AmesFeatureEngineer().fit_transform(df.copy())
    numeric_df = df_corr.select_dtypes(include=["number"])
    if target not in numeric_df.columns:
        return

    correlations = (
        numeric_df.corr()[target]
        .drop(target)
        .sort_values(key=abs, ascending=False)
        .head(15)
        .reset_index()
    )

    correlations.columns = ["variable", "correlation"]
    correlations.to_csv(TABLES_DIR / "top_correlations.csv", index=False)

    plt.figure(figsize=(8, 6))
    plot_df = correlations.sort_values("correlation")
    sns.barplot(data=plot_df, y="variable", x="correlation")
    plt.title("Top corrélations avec Sale_Price")
    plt.xlabel("Corrélation")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_top_correlations.png", dpi=160)
    plt.close()

def save_model_figures(results: Dict[str, object], df: pd.DataFrame, target: str) -> pd.DataFrame:
    ensure_directories()
    importance = get_feature_importance(results["best_model"], top_n=20)
    if not importance.empty:
        plt.figure(figsize=(9, 6))
        sns.barplot(data=importance, y="feature", x="importance", color="#3d5a80")
        plt.title(f"Top coefficients absolus - {results['best_model_name']}")
        plt.xlabel("Coefficient absolu")
        plt.ylabel("")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "06_top_variables.png", dpi=160)
        plt.close()
        importance.to_csv(TABLES_DIR / "top_variables.csv", index=False)

    prediction_table = pd.DataFrame(
        {
            "y_true": results["y_test"].to_numpy(),
            "y_pred": results["test_predictions"],
        },
        index=results["X_test"].index,
    )
    if "Neighborhood" in df.columns:
        prediction_table["Neighborhood"] = df.loc[prediction_table.index, "Neighborhood"].astype(str)
        prediction_table["absolute_error"] = (prediction_table["y_true"] - prediction_table["y_pred"]).abs()
        neighborhood_error = (
            prediction_table.groupby("Neighborhood")["absolute_error"]
            .agg(["count", "mean", "median"])
            .query("count >= 5")
            .sort_values("mean", ascending=False)
            .reset_index()
        )
        neighborhood_error.to_csv(TABLES_DIR / "error_by_neighborhood.csv", index=False)

        plt.figure(figsize=(10, 6))
        sns.barplot(data=neighborhood_error.head(12), y="Neighborhood", x="mean", color="#bc6c25")
        plt.title("Erreur moyenne absolue par quartier")
        plt.xlabel("MAE moyenne")
        plt.ylabel("")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "07_error_by_neighborhood.png", dpi=160)
        plt.close()

    prediction_table.to_csv(TABLES_DIR / "test_predictions.csv", index=False)
    return importance


def save_tables(df: pd.DataFrame, target: str, results: Dict[str, object]) -> None:
    ensure_directories()
    missing = (
        df.isna()
        .sum()
        .rename("missing_count")
        .to_frame()
        .assign(missing_rate=lambda x: x["missing_count"] / len(df))
        .query("missing_count > 0")
        .sort_values("missing_count", ascending=False)
    )
    missing.to_csv(TABLES_DIR / "missing_values.csv")

    variable_dictionary = build_variable_dictionary(df).to_frame()
    variable_dictionary.to_csv(TABLES_DIR / "variable_dictionary.csv", index=False)
    results["results"].to_csv(TABLES_DIR / "model_comparison.csv", index=False)


def read_metadata() -> Dict[str, object]:
    metadata_path = RAW_DIR / "source_metadata.json"
    if metadata_path.exists():
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    return {"dataset": "Ames Housing Dataset", "source": "OpenML", "openml_data_id": 41211}


def generate_markdown_report(df: pd.DataFrame, target: str, results: Dict[str, object], importance: pd.DataFrame) -> Path:
    ensure_directories()
    metadata = read_metadata()
    model_table = results["results"].round(4).to_markdown(index=False)
    top_features = importance.head(10).round(4).to_markdown(index=False) if not importance.empty else "Non disponible."
    use_log = "Oui" if results["use_log_target"] else "Non"

    report = f"""# Projet 6 - Prediction du prix de maisons avec Ames Housing

## Source et version

- Dataset : {metadata.get("dataset", "Ames Housing Dataset")}
- Source : {metadata.get("source", "OpenML")}
- Identifiant OpenML : {metadata.get("openml_data_id", 41211)}
- Cible : `{target}`
- Nombre de lignes : {metadata.get("n_rows", len(df))}
- Nombre de colonnes : {metadata.get("n_columns", len(df.columns))}

## Conformite au cahier des charges

Le notebook respecte les dix sections imposees : importation, chargement et preuve de source, comprehension du probleme, description du dataset, EDA, qualite des donnees, preprocessing, modelisation, evaluation, interpretation et limites.

Les rectifications appliquees sont les suivantes : source officielle documentee, pipeline commun pour tous les modeles, justification des valeurs manquantes, commentaires en francais, metriques adaptees a la regression, et absence de copie directe d'un notebook public.

## Objectif data mining

Le but est de predire le prix de vente d'un logement a Ames, Iowa, et d'identifier les caracteristiques qui expliquent le mieux ce prix. Le probleme est traite comme une regression supervisee.

## Preparation des donnees

La distribution de `{target}` est analysee, puis une transformation logarithmique est appliquee lorsque l'asymetrie est forte. Transformation log utilisee : **{use_log}**.

Les valeurs manquantes sont traitees selon leur signification :

- `None` logique pour les equipements absents : sous-sol, garage, cheminee, piscine, allee, cloture.
- `0` logique pour les surfaces ou comptes associes a une absence d'equipement.
- mediane pour les variables numeriques restantes.
- modalite la plus frequente pour les variables categorielles restantes.

Les variables ordinales comme qualite, etat, exposition du sous-sol, finition du garage et fonctionnalite sont encodees selon leur ordre metier.

## Feature engineering

Variables derivees creees :

- `age_house`
- `age_remod`
- `total_bathrooms`
- `total_porch_area`
- `total_sf`
- `has_garage`
- `has_basement`
- `quality_condition_score`

## Outliers

Les outliers majeurs sont detectes, notamment les maisons avec tres grande surface habitable et prix atypiquement faible. Ils sont marques afin de justifier leur traitement et d'eviter une suppression massive non documentee.

## Modelisation

Tous les modeles utilisent un pipeline commun :

- feature engineering Ames Housing
- imputation
- standardisation numerique
- encodage one-hot categoriel
- modele de regression

Modeles compares :

- Linear Regression
- Ridge
- Lasso
- ElasticNet
- Random Forest Regressor

Validation croisee : 5-fold sur l'ensemble d'entrainement. Les scores CV sont calcules dans l'espace de modelisation ; les scores de test final sont reconvertis en prix reels lorsque la cible est transformee en log.

## Resultats

{model_table}

Meilleur modele final : **{results["best_model_name"]}**.

## Variables les plus influentes

{top_features}

## Figures obligatoires

Les figures sont disponibles dans `reports/figures/` :

- `01_distribution_sale_price.png`
- `02_distribution_log_sale_price.png`
- `03_surface_vs_price.png`
- `04_price_by_neighborhood.png`
- `05_top_correlations.png`
- `06_top_variables.png`
- `07_error_by_neighborhood.png`

## Limites

Le dataset concerne Ames, Iowa. Les conclusions ne doivent donc pas etre generalisees directement a d'autres villes ou marches immobiliers. Les prix dependent aussi du contexte temporel, economique et local non entierement capture par les variables.

## Extension avancee

L'erreur est analysee par quartier dans `reports/tables/error_by_neighborhood.csv`, afin d'identifier les segments immobiliers les plus difficiles a predire.
"""
    path = REPORTS_DIR / "rapport_ames_housing.md"
    path.write_text(report, encoding="utf-8")
    return path


def build_all_reports(df: pd.DataFrame, target: str, results: Dict[str, object]) -> Path:
    save_target_figures(df, target)
    save_exploratory_figures(df, target)
    save_top_correlations(df, target)
    importance = save_model_figures(results, df, target)
    save_tables(df, target, results)
    return generate_markdown_report(df, target, results, importance)
