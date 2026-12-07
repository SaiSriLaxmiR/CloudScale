import numpy as np
import pandas as pd

from cloudscale.features import make_features
from cloudscale.policies import evaluate_policy, instances_for


def test_target_is_future_load():
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2024-01-01",
                periods=900,
                freq="5min",
            ),
            "requests": np.arange(900, dtype=float),
        }
    )
    featured = make_features(frame, horizon_steps=3)
    row = featured.iloc[0]
    assert row["target"] == row["requests"] + 3


def test_capacity_rounding():
    result = instances_for(
        np.array([1.0, 126.0, 127.0, 300.0]),
        instance_capacity=180.0,
        target_utilization=0.70,
    )
    assert result.tolist() == [1, 1, 2, 3]


def test_policy_metrics_detect_unserved_load():
    metrics = evaluate_policy(
        actual=np.array([50.0, 120.0, 310.0]),
        instances=np.array([1, 1, 2]),
        instance_capacity=150.0,
        price_per_instance_hour=0.12,
    )
    assert metrics["cost_usd"] > 0
    assert metrics["sla_violation_rate_pct"] > 0
    assert metrics["unserved_requests"] > 0
