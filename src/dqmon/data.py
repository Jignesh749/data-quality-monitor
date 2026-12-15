"""Daily 'orders' batches from an upstream system, with realistic incidents injected.

Normal behaviour already has weekly seasonality, a growth trend, holiday dips
and small random null rates, so a monitor that alerts on every wiggle is useless."""
from __future__ import annotations

import numpy as np
import pandas as pd

INCIDENTS = ["volume_drop", "null_spike", "schema_change", "duplicate_keys", "unit_change", "new_category", "late_arrival"]


def batch(day: int, rng: np.random.Generator, incident: str | None = None) -> tuple[pd.DataFrame, float]:
    """Returns (rows, hours_late)."""
    date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)
    weekday_mult = [1.0, 1.05, 1.05, 1.1, 1.25, 1.4, 0.8][date.dayofweek]
    holiday = date.strftime("%m-%d") in {"02-16", "04-03", "05-18", "07-01", "08-03", "09-07", "10-12"}
    n = int(rng.poisson(4000 * weekday_mult * (1 + 0.002 * day) * (0.7 if holiday else 1.0)))
    if incident == "volume_drop":
        n = int(n * rng.uniform(0.35, 0.6))          # one region's feed did not load
    df = pd.DataFrame({
        "order_id": np.arange(day * 1_000_000, day * 1_000_000 + n),
        "customer_id": rng.integers(1, 200_000, n),
        "amount": np.round(rng.lognormal(3.8, 0.7, n), 2),
        "channel": rng.choice(["web", "app", "store"], n, p=[0.45, 0.35, 0.20]),
        "province": rng.choice(["ON", "QC", "BC", "AB", "MB", "NS"], n, p=[0.4, 0.22, 0.14, 0.12, 0.05, 0.07]),
        "promo_code": np.where(rng.random(n) < 0.3, "SAVE10", None),
    })
    df.loc[rng.random(n) < 0.002, "customer_id"] = None     # baseline: a few guest checkouts
    late = float(abs(rng.normal(0.5, 0.3)))
    if incident == "null_spike":
        df.loc[rng.random(n) < rng.uniform(0.08, 0.25), "customer_id"] = None
    elif incident == "schema_change":
        df = df.rename(columns={"amount": "order_amount"})
    elif incident == "duplicate_keys":
        df = pd.concat([df, df.sample(frac=rng.uniform(0.02, 0.1), random_state=day)])
    elif incident == "unit_change":
        df["amount"] = (df["amount"] * 100).round(0)          # upstream switched to cents
    elif incident == "new_category":
        df.loc[rng.random(n) < 0.15, "channel"] = "marketplace"
    elif incident == "late_arrival":
        late = float(rng.uniform(6, 14))
    return df, late


def stream(days: int = 365, incident_rate: float = 0.07, seed: int = 21):
    """Yields (day, df, hours_late, incident). The first 30 days are clean (onboarding period)."""
    rng = np.random.default_rng(seed)
    for d in range(days):
        inc = rng.choice(INCIDENTS) if d >= 30 and rng.random() < incident_rate else None
        df, late = batch(d, rng, inc)
        yield d, df, late, inc
