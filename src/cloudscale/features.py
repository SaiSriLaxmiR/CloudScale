from __future__ import annotations

import numpy as np
import pandas as pd


LAGS = [1, 2, 3, 6, 12, 24, 48, 144, 288]
ROLLING_WINDOWS = [3, 6, 12, 24, 48, 144]


def make_features(frame: pd.DataFrame, horizon_steps: int = 3) -> pd.DataFrame:
    """Create leakage-safe temporal features for a future demand target."""
    out = frame.copy()
    ts = out["timestamp"]

    out["hour"] = ts.dt.hour
    out["minute"] = ts.dt.minute
    out["day_of_week"] = ts.dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    minute_of_day = out["hour"] * 60 + out["minute"]
    out["time_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
    out["time_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7)

    for lag in LAGS:
        out[f"lag_{lag}"] = out["requests"].shift(lag)

    history = out["requests"].shift(1)
    for window in ROLLING_WINDOWS:
        out[f"roll_mean_{window}"] = history.rolling(window).mean()
        out[f"roll_std_{window}"] = history.rolling(window).std()
        out[f"roll_max_{window}"] = history.rolling(window).max()

    out["target"] = out["requests"].shift(-horizon_steps)
    out["target_timestamp"] = out["timestamp"].shift(-horizon_steps)

    return out.dropna().reset_index(drop=True)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {"timestamp", "target_timestamp", "requests", "target"}
    return [column for column in frame.columns if column not in excluded]
