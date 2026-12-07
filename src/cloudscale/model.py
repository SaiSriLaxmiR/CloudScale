from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error


@dataclass
class ForecastArtifacts:
    point_model: object
    p90_model: object
    feature_names: list[str]
    model_name: str


def _candidate_models() -> dict[str, object]:
    return {
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=350,
            max_leaf_nodes=31,
            l2_regularization=0.3,
            random_state=42,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=450,
            min_samples_leaf=3,
            max_features=0.8,
            n_jobs=-1,
            random_state=42,
        ),
    }


def select_point_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_names: list[str],
) -> tuple[object, str, pd.DataFrame]:
    """Select the point forecaster using chronological validation MAE."""
    rows = []
    fitted = {}

    for name, model in _candidate_models().items():
        model.fit(train[feature_names], train["target"])
        prediction = np.maximum(0.0, model.predict(validation[feature_names]))
        rows.append(
            {
                "model": name,
                "validation_mae": float(
                    mean_absolute_error(validation["target"], prediction)
                ),
            }
        )
        fitted[name] = model

    table = pd.DataFrame(rows).sort_values("validation_mae").reset_index(drop=True)
    winner = str(table.iloc[0]["model"])
    return fitted[winner], winner, table


def train_quantile_model(
    train: pd.DataFrame,
    feature_names: list[str],
) -> GradientBoostingRegressor:
    model = GradientBoostingRegressor(
        loss="quantile",
        alpha=0.90,
        n_estimators=260,
        learning_rate=0.035,
        max_depth=3,
        min_samples_leaf=10,
        random_state=42,
    )
    model.fit(train[feature_names], train["target"])
    return model


def fit_final_models(
    training_frame: pd.DataFrame,
    feature_names: list[str],
    model_name: str,
) -> ForecastArtifacts:
    point = _candidate_models()[model_name]
    point.fit(training_frame[feature_names], training_frame["target"])
    p90 = train_quantile_model(training_frame, feature_names)
    return ForecastArtifacts(point, p90, feature_names, model_name)


def predict(artifacts: ForecastArtifacts, frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[["timestamp", "target_timestamp", "requests", "target"]].copy()
    X = frame[artifacts.feature_names]

    out["forecast"] = np.maximum(0.0, artifacts.point_model.predict(X))
    quantile = np.maximum(0.0, artifacts.p90_model.predict(X))
    out["p90_forecast"] = np.maximum(out["forecast"], quantile)
    return out


def forecast_metrics(prediction: pd.DataFrame) -> dict[str, float]:
    actual = prediction["target"].to_numpy()
    point = prediction["forecast"].to_numpy()
    naive = prediction["requests"].to_numpy()

    mae = mean_absolute_error(actual, point)
    naive_mae = mean_absolute_error(actual, naive)

    denominator = np.abs(actual) + np.abs(point) + 1e-6
    smape = np.mean(2 * np.abs(point - actual) / denominator) * 100

    return {
        "mae": float(mae),
        "rmse": float(mean_squared_error(actual, point) ** 0.5),
        "smape_pct": float(smape),
        "naive_mae": float(naive_mae),
        "mae_improvement_vs_naive_pct": float(
            (naive_mae - mae) / naive_mae * 100 if naive_mae else 0.0
        ),
        "p90_coverage_pct": float(
            np.mean(actual <= prediction["p90_forecast"].to_numpy()) * 100
        ),
    }
