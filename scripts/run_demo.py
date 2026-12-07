from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from cloudscale.data import load_workload
from cloudscale.features import feature_columns, make_features
from cloudscale.model import (
    fit_final_models,
    forecast_metrics,
    predict,
    select_point_model,
)
from cloudscale.policies import build_policies, tune_forecast_headroom


def pct_change(new: float, old: float) -> float:
    if old == 0:
        return 0.0
    return (new - old) / old * 100


def main() -> None:
    raw = load_workload()
    frame = make_features(raw, horizon_steps=3)
    features = feature_columns(frame)

    n = len(frame)
    train_end = int(n * 0.65)
    validation_end = int(n * 0.80)

    train = frame.iloc[:train_end].copy()
    validation = frame.iloc[train_end:validation_end].copy()
    test = frame.iloc[validation_end:].copy()

    _, selected_model, model_table = select_point_model(
        train,
        validation,
        features,
    )

    calibration_model = fit_final_models(train, features, selected_model)
    validation_prediction = predict(calibration_model, validation)

    headroom_factor, headroom_grid = tune_forecast_headroom(
        validation_prediction,
        instance_capacity=180.0,
        target_utilization=0.70,
        price=0.085,
    )

    train_plus_validation = pd.concat(
        [train, validation],
        ignore_index=True,
    )
    final_model = fit_final_models(
        train_plus_validation,
        features,
        selected_model,
    )
    test_prediction = predict(final_model, test)

    forecast = forecast_metrics(test_prediction)

    policy_timeseries, policies = build_policies(
        prediction=test_prediction,
        historical_target=train_plus_validation["target"],
        headroom_factor=headroom_factor,
        instance_capacity=180.0,
        target_utilization=0.70,
        price=0.085,
    )

    static = policies["Static P95"]
    reactive = policies["Reactive"]
    ml = policies["ML Forecast"]
    ml_p90 = policies["ML P90"]

    impact = {
        "cost_change_vs_reactive_pct": pct_change(
            ml["cost_usd"],
            reactive["cost_usd"],
        ),
        "cost_change_vs_static_pct": pct_change(
            ml["cost_usd"],
            static["cost_usd"],
        ),
        "sla_violation_change_vs_reactive_pct_points": (
            ml["sla_violation_rate_pct"]
            - reactive["sla_violation_rate_pct"]
        ),
        "unserved_request_change_vs_reactive_pct": pct_change(
            ml["unserved_requests"],
            reactive["unserved_requests"],
        ),
        "overprovisioning_change_vs_static_pct": pct_change(
            ml["overprovisioned_capacity"],
            static["overprovisioned_capacity"],
        ),
        "p90_cost_change_vs_reactive_pct": pct_change(
            ml_p90["cost_usd"],
            reactive["cost_usd"],
        ),
        "p90_sla_change_vs_reactive_pct_points": (
            ml_p90["sla_violation_rate_pct"]
            - reactive["sla_violation_rate_pct"]
        ),
    }

    results = {
        "project": "CloudScale",
        "dataset": {
            "source": "Numenta NAB realAWSCloudwatch ELB request count",
            "rows_raw": len(raw),
            "rows_modeling": len(frame),
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "start": str(raw["timestamp"].min()),
            "end": str(raw["timestamp"].max()),
        },
        "model_selection": {
            "selected_point_model": selected_model,
            "validation_results": model_table.to_dict(orient="records"),
        },
        "forecast": forecast,
        "capacity_assumptions": {
            "forecast_horizon_minutes": 15,
            "instance_capacity_requests_per_5min": 180.0,
            "target_utilization": 0.70,
            "simulated_price_per_instance_hour_usd": 0.085,
            "validation_selected_headroom_factor": headroom_factor,
        },
        "policies": policies,
        "impact": impact,
    }

    results_dir = Path("results")
    docs_data_dir = Path("docs/data")
    results_dir.mkdir(exist_ok=True)
    docs_data_dir.mkdir(parents=True, exist_ok=True)

    test_prediction.to_csv(
        results_dir / "forecast_test.csv",
        index=False,
    )
    policy_timeseries.to_csv(
        results_dir / "policy_timeseries.csv",
        index=False,
    )
    pd.DataFrame(policies).T.to_csv(
        results_dir / "policy_summary.csv"
    )
    headroom_grid.to_csv(
        results_dir / "headroom_validation.csv",
        index=False,
    )
    model_table.to_csv(
        results_dir / "model_selection.csv",
        index=False,
    )
    (results_dir / "results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )

    for filename in [
        "results.json",
        "policy_timeseries.csv",
        "forecast_test.csv",
        "policy_summary.csv",
        "model_selection.csv",
    ]:
        shutil.copy2(
            results_dir / filename,
            docs_data_dir / filename,
        )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
