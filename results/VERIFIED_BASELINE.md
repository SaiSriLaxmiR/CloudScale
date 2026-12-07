# Verified baseline results

These outputs were measured directly on the full public Numenta NAB AWS ELB request-count trace.

- Raw observations: **4,032**
- Modeling observations after lag construction: **3,741**
- Chronological split: 2,431 train / 561 validation / 749 test
- Horizon: **15 minutes**
- Portable model: **Ridge autoregression**, lambda selected on validation
- Test MAE: **43.20**
- Naive-current-load MAE: **59.17**
- MAE improvement vs naive: **26.98%**
- ML Forecast simulated cost vs Reactive: **-15.27%**
- ML Forecast simulated cost vs Static P95: **-50.00%**
- SLA violation change vs Reactive: **+0.80 percentage points**
- Overprovisioned capacity vs Static P95: **-60.99%**

Cost results use an explicit simulation assumption of $0.085 per instance-hour, 180 requests per 5-minute nominal instance capacity, and a 70% target utilization. They are not AWS billing claims.
