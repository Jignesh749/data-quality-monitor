# Data Quality Monitor for a Daily Pipeline

Watches a daily `orders` feed and raises an alert, with a plain-English reason, when a batch is broken, **before** the bad data reaches dashboards, finance reports or ML models. It learns what normal looks like instead of relying on hard-coded thresholds, then gets scored against a year of injected real-world incidents.

## The problem

Data pipelines rarely crash. They quietly load wrong data. An upstream team renames a column, a region's file doesn't arrive, a retry double-loads a batch, a system switches from dollars to cents, a new sales channel appears that no report knows about. Teams usually find out when an executive asks why revenue jumped 100×. "Data observability" tools exist to catch this, and this project builds the core logic.

## What it checks

| Check | How |
|---|---|
| Schema | Columns and types against the contract learned at onboarding |
| Freshness | Batch arrival vs a 4-hour SLA |
| Volume | Row count vs a **same-weekday** baseline (median and robust spread), with a **holiday calendar** |
| Nulls | Per-column null rate vs its recent history |
| Uniqueness | Duplicate primary keys |
| Drift | Population Stability Index of numeric columns vs a reference sample |
| New categories | Share of rows with values never seen before |

Batches that raise an alert are **quarantined from the baseline**, so a bad day can't teach the monitor that bad is normal.

## Results (one year of daily batches; 30-day onboarding, then 335 monitored days with 26 injected incidents)

| Incident | Hard-coded rules | Learned monitor |
|---|---|---|
| Volume drop (a region didn't load) | 0/3 | **3/3** |
| Null spike in `customer_id` | 5/5 | 5/5 |
| Schema change (`amount` → `order_amount`) | 3/3 | 3/3 |
| Duplicate keys (double load) | 0/6 | **6/6** |
| Unit change (dollars → cents) | 0/3 | **3/3** |
| New category (`marketplace` channel) | 0/2 | **2/2** |
| Late arrival | 0/4 | **4/4** |
| **Total caught** | **8/26** | **26/26** |
| False-alarm days (of 309 clean) | 0 | **0** (6 without the holiday calendar) |

- Hard-coded rules ("row count < 3,000", "nulls > 5%") miss most incidents. The **dollars-to-cents switch passes every one of them**, which is exactly the failure that ends up in a board deck.
- The first version of the learned monitor raised 6 false alarms. Every one fell on a statutory holiday (Family Day, Good Friday, Canada Day, Civic Holiday, Labour Day, Thanksgiving), when order volume legitimately dips. Adding a holiday calendar removed all six without losing a single real incident. Alert fatigue is the main reason teams switch monitors off, so this matters as much as detection.

Example alerts from `reports/alert_log.csv`:

```
nulls        customer_id  25.1% null vs usual 0.20%
uniqueness   order_id     322 duplicate keys
freshness                 batch arrived 11.8h late (SLA 4.0h)
schema                    missing ['amount'], unexpected ['order_amount']
drift        amount       PSI 8.28; median 4363.00 vs 44.78
```

## Run it

```bash
pip install -e ".[dev]"
data-quality-monitor --days 365 --incident-rate 0.07
pytest -q
```

## In production

Run `Monitor.check` as a step between ingestion and publishing (Airflow, Dagster or dbt pre-hooks), persist the learned baselines, and route `critical` alerts to Slack or PagerDuty. Learned checks complement, rather than replace, the explicit tests a team writes for business rules.

## Tech

Python · pandas · NumPy · robust statistics (median/MAD) · Population Stability Index · pytest · GitHub Actions
