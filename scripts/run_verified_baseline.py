from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cloudscale.data import load_workload


HORIZON = 3
MAX_LAG = 288
LAMBDAS = [0.01, 0.1, 1, 10, 100, 1000]


def _std(values: np.ndarray) -> float:
    value = float(np.std(values, ddof=1))
    return value if value > 0 else 1.0


def build_portable_features(raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = raw["requests"].to_numpy(float)
    timestamps = pd.to_datetime(raw["timestamp"])
    X, current, y, target_ts = [], [], [], []

    for i in range(MAX_LAG, len(raw) - HORIZON):
        t = timestamps.iloc[i]
        minute = t.hour * 60 + t.minute
        dow = t.dayofweek

        def hist(n: int) -> np.ndarray:
            return values[i - n : i]

        h3, h6, h12, h24, h48 = hist(3), hist(6), hist(12), hist(24), hist(48)
        row = [
            values[i],
            values[i - 1],
            values[i - 2],
            values[i - 3],
            values[i - 6],
            values[i - 12],
            values[i - 24],
            values[i - 48],
            values[i - 144],
            values[i - 288],
            np.mean(h3), _std(h3),
            np.mean(h6), _std(h6),
            np.mean(h12), _std(h12),
            np.mean(h24), _std(h24),
            np.mean(h48), _std(h48),
            np.sin(2 * np.pi * minute / 1440),
            np.cos(2 * np.pi * minute / 1440),
            np.sin(2 * np.pi * dow / 7),
            np.cos(2 * np.pi * dow / 7),
        ]
        X.append(row)
        current.append(values[i])
        y.append(values[i + HORIZON])
        target_ts.append(timestamps.iloc[i + HORIZON])

    return np.asarray(X), np.asarray(current), np.asarray(y), np.asarray(target_ts)


def fit_ridge(X: np.ndarray, y: np.ndarray, mean_: np.ndarray, std_: np.ndarray, lam: float) -> np.ndarray:
    Z = (X - mean_) / std_
    Z = np.column_stack([np.ones(len(Z)), Z])
    penalty = np.eye(Z.shape[1]) * lam
    penalty[0, 0] = 0
    return np.linalg.solve(Z.T @ Z + penalty, Z.T @ y)


def predict(beta: np.ndarray, X: np.ndarray, mean_: np.ndarray, std_: np.ndarray) -> np.ndarray:
    Z = (X - mean_) / std_
    Z = np.column_stack([np.ones(len(Z)), Z])
    return np.maximum(0.0, Z @ beta)


def main() -> None:
    raw = load_workload()
    X, current, y, target_ts = build_portable_features(raw)

    n = len(y)
    a, b = int(n * 0.65), int(n * 0.80)

    mean_ = X[:a].mean(axis=0)
    std_ = X[:a].std(axis=0, ddof=1)
    std_[std_ == 0] = 1

    candidates = []
    for lam in LAMBDAS:
        beta = fit_ridge(X[:a], y[:a], mean_, std_, lam)
        val_pred = predict(beta, X[a:b], mean_, std_)
        candidates.append(
            {
                "lambda": lam,
                "validation_mae": float(np.mean(np.abs(y[a:b] - val_pred))),
            }
        )

    best = min(candidates, key=lambda row: row["validation_mae"])

    combined_mean = X[:b].mean(axis=0)
    combined_std = X[:b].std(axis=0, ddof=1)
    combined_std[combined_std == 0] = 1

    beta = fit_ridge(X[:b], y[:b], combined_mean, combined_std, best["lambda"])
    point = predict(beta, X[b:], combined_mean, combined_std)
    naive = current[b:]
    actual = y[b:]

    mae = float(np.mean(np.abs(actual - point)))
    naive_mae = float(np.mean(np.abs(actual - naive)))

    output = {
        "rows_raw": len(raw),
        "rows_modeling": n,
        "train_rows": a,
        "validation_rows": b - a,
        "test_rows": n - b,
        "selected_lambda": best["lambda"],
        "test_mae": mae,
        "naive_mae": naive_mae,
        "mae_improvement_vs_naive_pct": (naive_mae - mae) / naive_mae * 100,
    }

    Path("results").mkdir(exist_ok=True)
    Path("results/portable_baseline_check.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
