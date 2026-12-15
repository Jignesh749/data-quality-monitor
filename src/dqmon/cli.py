"""Replay a year of batches and score each monitor against the injected incidents."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from .data import INCIDENTS, stream

# Canadian statutory holidays in 2026 (Family Day, Good Friday, Victoria Day, Canada Day, Civic, Labour, Thanksgiving)
HOLIDAYS_2026 = {"2026-02-16", "2026-04-03", "2026-05-18", "2026-07-01", "2026-08-03", "2026-09-07", "2026-10-12"}
from .monitor import Monitor, static_rules

EXPECTED = {"volume_drop": {"volume"}, "null_spike": {"nulls"}, "schema_change": {"schema"}, "duplicate_keys": {"uniqueness"},
            "unit_change": {"drift"}, "new_category": {"new_category"}, "late_arrival": {"freshness"}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--incident-rate", type=float, default=0.07)
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)

    mon, mon_nocal = Monitor(holidays=HOLIDAYS_2026), Monitor()
    rows, log = [], []
    for day, df, late, inc in stream(a.days, a.incident_rate):
        ts = pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)
        wd, date = ts.dayofweek, ts.strftime("%Y-%m-%d")
        if day < 30:
            mon.learn(df, wd, date in HOLIDAYS_2026)
            mon_nocal.learn(df, wd)
            continue
        learned = mon.check(df, wd, late, date)
        nocal = mon_nocal.check(df, wd, late, date)
        static = static_rules(df, late)
        rows.append({"day": day, "incident": inc, "learned": {x.check for x in learned}, "static": {x.check for x in static},
                     "learned_no_holiday_calendar": {x.check for x in nocal}})
        log += [{"day": day, "incident": inc, "check": x.check, "column": x.column, "severity": x.severity, "detail": x.detail} for x in learned]
        if not learned:             # only learn from batches that look healthy (quarantine the rest)
            mon.learn(df, wd, date in HOLIDAYS_2026)
        if not nocal:
            mon_nocal.learn(df, wd)

    res = pd.DataFrame(rows)
    report = {"days_monitored": len(res), "incident_days": int(res.incident.notna().sum()), "monitors": {}}
    for m in ("static", "learned_no_holiday_calendar", "learned"):
        caught = Counter()
        for r in res[res.incident.notna()].itertuples():
            caught[r.incident] += bool(EXPECTED[r.incident] & getattr(r, m))
        clean = res[res.incident.isna()]
        false_days = int(clean[m].map(bool).sum())
        total = res.incident.value_counts()
        report["monitors"][m] = {
            "incidents_caught": f"{sum(caught.values())}/{int(total.sum())}",
            "by_type": {k: f"{caught[k]}/{int(total.get(k, 0))}" for k in INCIDENTS if total.get(k, 0)},
            "false_alarm_days": f"{false_days}/{len(clean)}",
        }
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    pd.DataFrame(log).to_csv(out / "alert_log.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(pd.DataFrame(log).drop_duplicates("check").head(8).to_string(index=False))


if __name__ == "__main__":
    main()
