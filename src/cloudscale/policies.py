from __future__ import annotations

import math

import numpy as np
import pandas as pd


def instances_for(
    expected_load: np.ndarray,
    instance_capacity: float,
    target_utilization: float,
) -> np.ndarray:
    safe_capacity = instance_capacity * target_utilization
    return np.maximum(
        1,
        np.ceil(np.maximum(expected_load, 0.0) / safe_capacity),
    ).astype(int)


def evaluate_policy(
    actual: np.ndarray,
    instances: np.ndarray,
    instance_capacity: float,
    price_per_instance_hour: float,
    interval_minutes: int = 5,
) -> dict[str, float]:
    capacity = instances * instance_capacity
    unmet = np.maximum(0.0, actual - capacity)
    utilization = np.divide(
        actual,
        capacity,
        out=np.zeros_like(actual, dtype=float),
        where=capacity > 0,
    )
    cost = instances * price_per_instance_hour * (interval_minutes / 60)

    return {
        "cost_usd": float(cost.sum()),
        "sla_violation_rate_pct": float(np.mean(unmet > 0) * 100),
        "unserved_requests": float(unmet.sum()),
        "mean_utilization_pct": float(np.mean(np.minimum(utilization, 1.0)) * 100),
        "overprovisioned_capacity": float(np.maximum(0.0, capacity - actual).sum()),
        "mean_instances": float(np.mean(instances)),
        "peak_instances": int(np.max(instances)),
    }


def tune_forecast_headroom(
    validation_prediction: pd.DataFrame,
    instance_capacity: float,
    target_utilization: float,
    price: float,
) -> tuple[float, pd.DataFrame]:
    """Minimize cost subject to matching reactive reliability on validation data."""
    actual = validation_prediction["target"].to_numpy(float)

    reactive_instances = instances_for(
        validation_prediction["requests"].to_numpy(float),
        instance_capacity,
        target_utilization,
    )
    reactive = evaluate_policy(actual, reactive_instances, instance_capacity, price)

    rows = []
    for factor in np.round(np.arange(0.75, 2.01, 0.025), 3):
        instances = instances_for(
            validation_prediction["forecast"].to_numpy(float) * factor,
            instance_capacity,
            target_utilization,
        )
        metrics = evaluate_policy(actual, instances, instance_capacity, price)

        feasible = (
            metrics["sla_violation_rate_pct"]
            <= reactive["sla_violation_rate_pct"] + 0.25
            and metrics["unserved_requests"]
            <= reactive["unserved_requests"] * 1.02 + 1e-9
        )

        metrics["headroom_factor"] = float(factor)
        metrics["feasible"] = bool(feasible)
        metrics["objective"] = (
            metrics["cost_usd"]
            + max(
                0.0,
                metrics["sla_violation_rate_pct"]
                - reactive["sla_violation_rate_pct"],
            )
            * 3.0
            + max(
                0.0,
                metrics["unserved_requests"] - reactive["unserved_requests"],
            )
            * 0.002
        )
        rows.append(metrics)

    grid = pd.DataFrame(rows)
    feasible_grid = grid[grid["feasible"]]

    if len(feasible_grid):
        chosen = feasible_grid.sort_values(
            ["cost_usd", "unserved_requests", "sla_violation_rate_pct"]
        ).iloc[0]
    else:
        chosen = grid.sort_values(["objective", "cost_usd"]).iloc[0]

    return float(chosen["headroom_factor"]), grid


def build_policies(
    prediction: pd.DataFrame,
    historical_target: pd.Series,
    headroom_factor: float,
    instance_capacity: float = 180.0,
    target_utilization: float = 0.70,
    price: float = 0.085,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    actual = prediction["target"].to_numpy(float)

    static_load = float(np.quantile(historical_target.to_numpy(float), 0.95))
    static_instances = max(
        1,
        math.ceil(static_load / (instance_capacity * target_utilization)),
    )

    policies = {
        "Static P95": np.full(len(prediction), static_instances, dtype=int),
        "Reactive": instances_for(
            prediction["requests"].to_numpy(float),
            instance_capacity,
            target_utilization,
        ),
        "ML Forecast": instances_for(
            prediction["forecast"].to_numpy(float) * headroom_factor,
            instance_capacity,
            target_utilization,
        ),
        "ML P90": instances_for(
            prediction["p90_forecast"].to_numpy(float),
            instance_capacity,
            target_utilization,
        ),
    }

    summary = {}
    rows = []

    for name, instances in policies.items():
        summary[name] = evaluate_policy(
            actual,
            instances,
            instance_capacity,
            price,
        )

        for timestamp, load, count in zip(
            prediction["target_timestamp"],
            actual,
            instances,
        ):
            rows.append(
                {
                    "timestamp": timestamp,
                    "policy": name,
                    "actual_requests": float(load),
                    "instances": int(count),
                    "capacity": float(count * instance_capacity),
                    "sla_violation": int(load > count * instance_capacity),
                }
            )

    return pd.DataFrame(rows), summary
