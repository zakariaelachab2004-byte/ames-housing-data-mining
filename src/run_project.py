from __future__ import annotations

import joblib

from .config import MODELS_DIR, ensure_directories
from .data import load_local_or_openml
from .features import detect_major_outliers
from .modeling import train_and_compare
from .reporting import build_all_reports


def main() -> None:
    ensure_directories()
    df, target = load_local_or_openml()
    df = detect_major_outliers(df, target)

    # Les outliers sont documentes. On les retire de l'entrainement seulement s'ils correspondent
    # au cas Ames classique : surface tres grande et prix anormalement bas.
    modeling_df = df.loc[~df["is_major_outlier"]].drop(columns=["is_major_outlier"])
    results = train_and_compare(modeling_df, target)

    report_path = build_all_reports(modeling_df, target, results)
    joblib.dump(results["best_model"], MODELS_DIR / "best_ames_housing_model.joblib")

    print(f"Rapport genere : {report_path}")
    print(f"Meilleur modele : {results['best_model_name']}")
    print(results["results"].to_string(index=False))


if __name__ == "__main__":
    main()
