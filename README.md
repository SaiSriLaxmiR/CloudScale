# CloudScale

**ML-driven cloud capacity planning: forecast workload, quantify uncertainty, and make cost-aware autoscaling decisions.**

<p align="center">
  <img src="assets/dashboard_preview.svg" alt="CloudScale dashboard preview" width="100%" />
</p>

CloudScale is an operational decision-science project that predicts cloud workload **15 minutes ahead** and turns those predictions into capacity decisions. Rather than stopping at forecast accuracy, it evaluates provisioning policies on **cost, SLA risk, utilization, unserved demand, and overprovisioning**.

<p align="center">
  <img src="assets/architecture.svg" alt="CloudScale architecture" width="100%" />
</p>

## Verified AWS-trace baseline

The committed demo results were measured directly on the full public **Numenta NAB AWS ELB request-count trace**: **4,032 observations** spanning April 10–24, 2014.

| Metric | Verified result |
| --- | ---: |
| 15-minute forecast MAE | **43.20 requests** |
| Current-load naive MAE | **59.17 requests** |
| MAE improvement vs naive | **26.98%** |
| ML Forecast cost vs Reactive | **−15.27%** |
| ML Forecast cost vs Static P95 | **−50.00%** |
| Overprovisioned capacity vs Static P95 | **−60.99%** |
| SLA violation change vs Reactive | **+0.80 pp** |

The low-cost ML policy therefore exposes the real operational trade-off instead of hiding it: **15.27% lower simulated cost than reactive scaling at the expense of 0.80 percentage points of additional SLA violations** on the held-out test period.

> Cost results are simulation outputs under explicit assumptions—not AWS billing claims. The committed verified baseline uses a portable Ridge autoregression so the reported numbers can be independently checked without relying on a cloud runner.

## Visual results

<p align="center">
  <img src="assets/forecast_vs_actual.svg" alt="Forecast vs actual workload" width="49%" />
  <img src="assets/cost_sla_frontier.svg" alt="Cost reliability frontier" width="49%" />
</p>
<p align="center">
  <img src="assets/policy_cost.svg" alt="Policy cost comparison" width="49%" />
  <img src="assets/capacity_decisions.svg" alt="Capacity decisions" width="49%" />
</p>

## What CloudScale demonstrates

- **Real AWS workload trace** from NAB `realAWSCloudwatch`
- **15-minute-ahead forecasting** with lag, rolling-statistic, and cyclical time features
- **Chronological train / validation / test split** to prevent future leakage
- **Validation-selected model/hyperparameters**
- **P90 uncertainty envelope** for risk-aware planning
- **Static P95, Reactive, ML Forecast, and ML P90** capacity policies
- Headroom calibration using validation data rather than tuning on the test set
- Operational metrics: **cost, SLA violations, utilization, unserved requests, overprovisioning**
- Interactive HTML/CSS/JavaScript dashboard
- Automated Python benchmark and GitHub Actions workflow
- Advanced model implementation comparing **HistGradientBoosting** and **ExtraTrees**

## Decision pipeline

```text
Real AWS ELB workload
        ↓
temporal + lag + rolling features
        ↓
15-minute workload forecast
        ↓
forecast uncertainty / headroom calibration
        ↓
┌──────────────┬──────────────┬──────────────┬──────────────┐
│ Static P95   │ Reactive     │ ML Forecast  │ ML P90       │
└──────────────┴──────────────┴──────────────┴──────────────┘
        ↓
cost · SLA risk · utilization · unserved demand · waste
```

## Repository layout

```text
src/cloudscale/
  data.py          # public AWS workload ingestion
  features.py      # leakage-safe temporal feature engineering
  model.py         # advanced forecasting + model selection
  policies.py      # capacity decision policies and simulation

scripts/
  run_verified_baseline.py  # portable reproducibility check
  run_demo.py               # advanced end-to-end benchmark
  make_charts.py            # report visualizations

results/
  results.json
  forecast_test.csv
  policy_summary.csv
  policy_timeseries.csv
  headroom_validation.csv
  VERIFIED_BASELINE.md

docs/
  index.html        # interactive browser dashboard
  data/             # measured demo outputs

assets/
  architecture.svg
  dashboard_preview.svg
  forecast_vs_actual.svg
  policy_cost.svg
  cost_sla_frontier.svg
  capacity_decisions.svg
```

## Run the verified baseline

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
python scripts/run_verified_baseline.py
```

## Run the advanced benchmark

```bash
python scripts/run_demo.py
python scripts/make_charts.py
```

The advanced benchmark compares gradient-boosted tree models on the chronological validation period, retrains the selected model on train+validation, produces a P90 forecast, calibrates capacity headroom, and evaluates the final policies on the held-out test segment.

## Interactive demo

Open `docs/index.html` after cloning the repository. The dashboard lets you:

- switch between provisioning policies
- inspect final-24-hour capacity behavior
- compare cost and reliability
- change the simulated per-instance hourly price
- inspect forecast and operational KPI cards

The `docs/` folder is GitHub-Pages ready. This repository is currently private, so publishing the demo requires enabling Pages or making an equivalent public deployment.

## Methodology

The forecast target is workload **three 5-minute intervals ahead**. Features include current/recent workload, longer lags, rolling means and standard deviations, and cyclic time-of-day/day-of-week signals.

The verified baseline uses **2,431 training**, **561 validation**, and **749 test** observations after lag construction. Ridge regularization is selected on validation data, then the final model is evaluated once on the chronological test set.

For the operational simulation:

- nominal instance capacity: **180 requests / 5 min**
- target utilization: **70%**
- simulated price: **$0.085 / instance-hour**
- decision interval: **5 minutes**

These values are explicit experiment parameters designed to evaluate policy trade-offs consistently.

## Data attribution

CloudScale uses `elb_request_count_8c0756.csv` from the [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB). NAB is distributed under the MIT License. The source trace is downloaded at runtime rather than redistributed.

## Tech

`Python` · `Pandas` · `NumPy` · `scikit-learn` · `Time Series` · `Gradient Boosting` · `ExtraTrees` · `Ridge` · `Matplotlib` · `GitHub Actions` · `HTML/CSS/JavaScript`

## Author

**Sai Sri Laxmi Ryakam**
