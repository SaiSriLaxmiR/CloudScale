# CloudScale Model & Decision Card

## Purpose

CloudScale demonstrates an end-to-end operational decision-science workflow: forecast near-term workload, quantify uncertainty, convert forecasts into capacity actions, and evaluate business/operational trade-offs.

## Data

The verified demo uses the public Numenta Anomaly Benchmark AWS ELB request-count trace (`realAWSCloudwatch/elb_request_count_8c0756.csv`).

The committed baseline contains 4,032 raw observations. After constructing 288-step historical lags, 3,741 observations remain for modeling and are split chronologically into train, validation, and test periods.

## Prediction target

Forecast request count 15 minutes ahead (three 5-minute intervals).

## Verified baseline

The portable verified baseline uses Ridge autoregression with lag, rolling-statistic, and cyclical calendar features. Regularization is selected only on the chronological validation period.

The repository also contains an advanced benchmark that compares HistGradientBoosting and ExtraTrees regressors.

## Decision layer

Forecasts are converted into integer capacity choices under explicit simulation assumptions:

- nominal capacity: 180 requests per 5 minutes per instance
- target utilization: 70%
- simulated instance price: $0.085 per instance-hour
- decision interval: 5 minutes

Policies compared:

- Static P95
- Reactive
- ML Forecast
- ML P90

## Evaluation

Forecast metrics include MAE, RMSE, sMAPE, naive-baseline MAE, and P90 coverage.

Operational metrics include simulated cost, SLA-violation rate, unserved demand, mean utilization, overprovisioned capacity, and peak provisioned instances.

## Limitations

- The dataset is an historical AWS CloudWatch trace and does not represent all modern production workloads.
- Capacity and price assumptions are experiment parameters, not specifications for any AWS instance type.
- The simulation omits instance startup time, minimum billing granularity, multi-resource constraints, network saturation, and regional failure modes.
- A lower-cost policy may increase SLA risk. CloudScale reports that trade-off rather than presenting cost reduction as a free improvement.

## Intended use

Portfolio, education, experimentation, and decision-science demonstrations. It is not a production autoscaler or an AWS cost recommendation system.
