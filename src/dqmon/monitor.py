"""A monitor that learns what 'normal' looks like for a table and checks each new batch.

Checks: schema contract, volume vs a weekday-aware baseline, per-column null rate,
primary-key uniqueness, numeric distribution drift (PSI), unseen categories, and
freshness. Each check returns an alert with a plain-English reason."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Alert:
    check: str
    column: str | None
    detail: str
    severity: str = "warn"


def psi(expected: np.ndarray, actual: np.ndarray, bins: np.ndarray) -> float:
    """Population Stability Index between a reference sample and a new sample."""
    e = np.histogram(expected, bins)[0] / max(len(expected), 1)
    a = np.histogram(actual, bins)[0] / max(len(actual), 1)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


@dataclass
class Monitor:
    key: str = "order_id"
    window: int = 28
    z_volume: float = 4.0
    psi_alert: float = 0.25
    freshness_hours: float = 4.0
    holidays: set = field(default_factory=set)        # dates (YYYY-MM-DD) when lower volume is expected
    holiday_factor: float = 0.7
    schema: dict | None = None
    volumes: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=8)))   # per weekday
    null_hist: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=28)))
    ref_numeric: dict = field(default_factory=dict)
    categories: dict = field(default_factory=dict)

    def learn(self, df: pd.DataFrame, weekday: int, is_holiday: bool = False):
        if is_holiday:          # keep holiday volumes out of the weekday baseline
            return
        if self.schema is None:
            self.schema = {c: str(t) for c, t in df.dtypes.items()}
        self.volumes[weekday].append(len(df))
        for c in df.columns:
            self.null_hist[c].append(df[c].isna().mean())
        for c in df.select_dtypes("number").columns:
            if c in (self.key, "customer_id"):
                continue
            s = df[c].dropna().to_numpy()
            self.ref_numeric[c] = s if c not in self.ref_numeric else np.concatenate([self.ref_numeric[c], s])[-50_000:]
        for c in df.select_dtypes(exclude="number").columns:
            self.categories.setdefault(c, set()).update(df[c].dropna().unique())

    def check(self, df: pd.DataFrame, weekday: int, hours_late: float, date: str | None = None) -> list[Alert]:
        alerts: list[Alert] = []
        # schema contract
        cols = {c: str(t) for c, t in df.dtypes.items()}
        missing, added = set(self.schema) - set(cols), set(cols) - set(self.schema)
        if missing or added:
            alerts.append(Alert("schema", None, f"missing {sorted(missing)}, unexpected {sorted(added)}", "critical"))
        # freshness
        if hours_late > self.freshness_hours:
            alerts.append(Alert("freshness", None, f"batch arrived {hours_late:.1f}h late (SLA {self.freshness_hours}h)", "critical"))
        # volume vs same weekday history (robust z-score with a floor on the spread)
        hist = np.array(self.volumes[weekday])
        if len(hist) >= 3:
            med = np.median(hist) * (self.holiday_factor if date in self.holidays else 1.0)
            spread = max(1.4826 * np.median(np.abs(hist - med)), 0.06 * med)
            z = (len(df) - med) / spread
            if abs(z) > self.z_volume:
                alerts.append(Alert("volume", None, f"{len(df):,} rows vs typical {med:,.0f} for this weekday (z={z:.1f})", "critical" if z < 0 else "warn"))
        # nulls: alert when the rate is far above anything seen recently
        for c in df.columns:
            h = np.array(self.null_hist.get(c, []))
            rate = df[c].isna().mean()
            if len(h) >= 7 and c != "promo_code":
                limit = max(h.max() * 3, h.mean() + 0.01)
                if rate > limit:
                    alerts.append(Alert("nulls", c, f"{rate:.1%} null vs usual {h.mean():.2%}"))
        # uniqueness
        if self.key in df and df[self.key].duplicated().any():
            alerts.append(Alert("uniqueness", self.key, f"{df[self.key].duplicated().sum():,} duplicate keys", "critical"))
        # numeric drift
        for c, ref in self.ref_numeric.items():
            if c in df:
                bins = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
                bins[0], bins[-1] = -np.inf, np.inf
                v = psi(ref, df[c].dropna().to_numpy(), bins)
                if v > self.psi_alert:
                    alerts.append(Alert("drift", c, f"PSI {v:.2f}; median {df[c].median():.2f} vs {np.median(ref):.2f}"))
        # unseen categories above a small share
        for c, known in self.categories.items():
            if c in df:
                share = (~df[c].dropna().isin(known)).mean() if df[c].notna().any() else 0
                if share > 0.01:
                    new = sorted(set(df[c].dropna().unique()) - known)[:3]
                    alerts.append(Alert("new_category", c, f"{share:.1%} of rows have unseen values {new}"))
        return alerts


def static_rules(df: pd.DataFrame, hours_late: float) -> list[Alert]:
    """The thresholds teams typically hard-code on day one."""
    out = []
    if len(df) < 3000:
        out.append(Alert("volume", None, "row count < 3000"))
    if "amount" not in df:
        out.append(Alert("schema", None, "amount missing"))
    if df.isna().mean().drop("promo_code", errors="ignore").max() > 0.05:
        out.append(Alert("nulls", None, "a column is >5% null"))
    if hours_late > 12:
        out.append(Alert("freshness", None, "batch >12h late"))
    return out
