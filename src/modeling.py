from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CV_FOLDS, RANDOM_STATE, TEST_SIZE
from .features import AmesFeatureEngineer


def should_log_transform(y: pd.Series) -> bool:
    return abs(pd.to_numeric(y, errors="coerce").skew()) > 1


def split_features_target(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[target])
    y = pd.to_numeric(df[target], errors="coerce")
    mask = y.notna()
    return X.loc[mask].copy(), y.loc[mask].copy()


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_models() -> Dict[str, object]:
    return {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=10.0, random_state=RANDOM_STATE),
        "Lasso": Lasso(alpha=0.001, max_iter=20000, random_state=RANDOM_STATE),
        "ElasticNet": ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=20000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def make_pipeline(model, X: pd.DataFrame) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", AmesFeatureEngineer()),
            ("preprocess", make_preprocessor(AmesFeatureEngineer().fit_transform(X))),
            ("model", model),
        ]
    )


def inverse_target(values: np.ndarray, use_log: bool) -> np.ndarray:
    return np.expm1(values) if use_log else values


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": rmse,
        "R2": r2_score(y_true, y_pred),
    }


def train_and_compare(df: pd.DataFrame, target: str) -> Dict[str, object]:
    X, y = split_features_target(df, target)
    use_log = should_log_transform(y)
    y_model = np.log1p(y) if use_log else y

    X_train, X_test, y_train_model, y_test_model, y_train_raw, y_test_raw = train_test_split(
        X,
        y_model,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fitted_models = {}
    for name, model in make_models().items():
        pipeline = make_pipeline(model, X_train)
        scoring = {
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        }
        scores = cross_validate(pipeline, X_train, y_train_model, cv=cv, scoring=scoring, n_jobs=-1)
        pipeline.fit(X_train, y_train_model)
        fitted_models[name] = pipeline

        test_pred_model = pipeline.predict(X_test)
        test_pred = inverse_target(test_pred_model, use_log)
        metrics = evaluate_predictions(y_test_raw, test_pred)
        rows.append(
            {
                "model": name,
                "cv_MAE_model_space": -scores["test_mae"].mean(),
                "cv_RMSE_model_space": -scores["test_rmse"].mean(),
                "cv_R2": scores["test_r2"].mean(),
                "test_MAE": metrics["MAE"],
                "test_RMSE": metrics["RMSE"],
                "test_R2": metrics["R2"],
            }
        )

    results = pd.DataFrame(rows).sort_values("test_RMSE", ascending=True)
    best_name = results.iloc[0]["model"]
    best_model = fitted_models[best_name]
    test_predictions = inverse_target(best_model.predict(X_test), use_log)

    return {
        "use_log_target": use_log,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train_raw,
        "y_test": y_test_raw,
        "results": results,
        "models": fitted_models,
        "best_model_name": best_name,
        "best_model": best_model,
        "test_predictions": test_predictions,
    }


def get_feature_importance(pipeline: Pipeline, top_n: int = 20) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(np.ravel(model.coef_))
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    return (
        pd.DataFrame({"feature": names, "importance": values})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
