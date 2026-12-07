from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd


Path("assets").mkdir(exist_ok=True)

prediction = pd.read_csv("results/forecast_test.csv")
policies_long = pd.read_csv("results/policy_timeseries.csv")
with open("results/results.json") as handle:
    results = json.load(handle)

window = prediction.tail(min(576, len(prediction))).copy()
window["target_timestamp"] = pd.to_datetime(window["target_timestamp"])
x = window["target_timestamp"]

fig, ax = plt.subplots(figsize=(12, 4.8))
ax.plot(x, window["target"], label="Actual workload", linewidth=1.8)
ax.plot(x, window["forecast"], label="15-min ML forecast", linewidth=1.6)
ax.fill_between(
    x,
    window["forecast"],
    window["p90_forecast"],
    alpha=0.12,
    label="Forecast → P90 envelope",
)
ax.set_title("Cloud workload: actual vs 15-minute forecast")
ax.set_ylabel("Requests / 5 min")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("assets/forecast_vs_actual.png", dpi=180)
plt.close(fig)

summary = pd.DataFrame(results["policies"]).T

fig, ax = plt.subplots(figsize=(8, 4.7))
ax.bar(summary.index, summary["cost_usd"])
ax.set_title("Autoscaling policy cost comparison")
ax.set_ylabel("Simulated cost ($)")
ax.tick_params(axis="x", rotation=15)
fig.tight_layout()
fig.savefig("assets/policy_cost.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.7))
ax.scatter(
    summary["cost_usd"],
    summary["sla_violation_rate_pct"],
    s=120,
)
for name, row in summary.iterrows():
    ax.annotate(
        name,
        (row["cost_usd"], row["sla_violation_rate_pct"]),
        xytext=(7, 7),
        textcoords="offset points",
    )
ax.set_xlabel("Simulated cost ($)")
ax.set_ylabel("SLA violation rate (%)")
ax.set_title("Cost–reliability frontier")
fig.tight_layout()
fig.savefig("assets/cost_sla_frontier.png", dpi=180)
plt.close(fig)

policies_long["timestamp"] = pd.to_datetime(
    policies_long["timestamp"]
)
cutoff = policies_long["timestamp"].max() - pd.Timedelta(days=1)
recent = policies_long[policies_long["timestamp"] >= cutoff]

fig, ax = plt.subplots(figsize=(12, 4.8))
for name, group in recent.groupby("policy"):
    ax.step(
        group["timestamp"],
        group["instances"],
        where="post",
        label=name,
    )
ax.set_title("Capacity decisions over the final 24 hours")
ax.set_ylabel("Provisioned instances")
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
fig.savefig("assets/capacity_decisions.png", dpi=180)
plt.close(fig)
