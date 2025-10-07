"""Model training utilities for Dakota outcome prediction."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    outcome_column: str
    algorithm: str = "random_forest"
    test_size: float = 0.2
    random_state: int = 42
    n_estimators: int = 200
    max_depth: int | None = None


SUPPORTED_ALGORITHMS = {"linear_regression", "random_forest"}


def build_model_pipeline(feature_df: pd.DataFrame, config: TrainingConfig) -> Tuple[Pipeline, pd.Series, pd.DataFrame]:
    if config.algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm: {config.algorithm}")

    target = feature_df[config.outcome_column]
    features = feature_df.drop(columns=[config.outcome_column])

    numeric_features = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = sorted(set(features.columns) - set(numeric_features))

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = []
    if numeric_features:
        transformers.append(("num", numeric_transformer, numeric_features))
    if categorical_features:
        transformers.append(("cat", categorical_transformer, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    if config.algorithm == "linear_regression":
        model = LinearRegression()
    else:
        model = RandomForestRegressor(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            random_state=config.random_state,
            n_jobs=-1,
        )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    return pipeline, target, features


def train_model(feature_df: pd.DataFrame, config: TrainingConfig) -> Dict[str, object]:
    pipeline, target, features = build_model_pipeline(feature_df, config)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "r2": r2_score(y_test, predictions),
        "rmse": mean_squared_error(y_test, predictions, squared=False),
        "mae": mean_absolute_error(y_test, predictions),
    }

    logger.info("Model evaluation metrics: %s", metrics)
    return {"metrics": metrics, "pipeline": pipeline, "X_test": X_test, "y_test": y_test, "predictions": predictions}


def compute_feature_importance(trained_pipeline: Pipeline) -> pd.DataFrame:
    preprocessor: ColumnTransformer = trained_pipeline.named_steps["preprocessor"]
    model = trained_pipeline.named_steps["model"]

    feature_names: list[str] = []

    numeric_transformer: Pipeline | None = preprocessor.named_transformers_.get("num") if hasattr(preprocessor, "named_transformers_") else None
    if numeric_transformer is not None:
        feature_names.extend(numeric_transformer.named_steps["imputer"].feature_names_in_.tolist())

    categorical_transformer: Pipeline | None = preprocessor.named_transformers_.get("cat") if hasattr(preprocessor, "named_transformers_") else None
    if categorical_transformer is not None:
        ohe: OneHotEncoder = categorical_transformer.named_steps["encoder"]
        feature_names.extend(ohe.get_feature_names_out().tolist())

    importances: np.ndarray
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    else:
        raise ValueError("The wrapped model does not expose feature importance information.")

    if len(feature_names) != len(importances):
        feature_names = [f"feature_{idx}" for idx in range(len(importances))]

    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    importance_df.sort_values("importance", ascending=False, inplace=True)
    return importance_df


def save_artifacts(output_dir: Path, trained_pipeline: Pipeline, metrics: Dict[str, float], feature_importance: pd.DataFrame) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    metrics_path = output_dir / "metrics.json"
    importance_path = output_dir / "feature_importance.csv"

    joblib.dump(trained_pipeline, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2))
    feature_importance.to_csv(importance_path, index=False)

    logger.info("Saved model artifacts to %s", output_dir)
