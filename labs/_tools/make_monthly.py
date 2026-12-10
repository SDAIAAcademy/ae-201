"""Write data/monthly_counts.csv and print the forecasting figures of Day 4, session 3 (trainer tool).

    uv run python _tools/make_monthly.py            # from labs/; deterministic

Two synthetic monthly series of Rayhan Family Clinics over 48 months (October 2022 to September 2026), each
split by category, with a trend, a yearly season and noise:

    lab_tests       tests run by the network's laboratory, by panel        (the slides of Day 4, session 3)
    vaccine_doses   doses given at the clinics, by vaccine group            (the stretch item of Lab 4.3)

One category in each series changes level during the last year, which no baseline built from the past can see.
The slides quote the lab_tests figures this script prints; the lab computes the vaccine_doses ones itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))
import rayhan as U  # noqa: E402

OUT = U.DATA / "monthly_counts.csv"
MONTHS = pd.period_range("2022-10", "2026-09", freq="M")          # 48 months; month 1 is October 2022
HISTORY = 36                                                      # months 1 to 36 known; 37 to 48 forecast

# level in month 1, yearly growth, a season by calendar month (1 = January), noise, optional step change
SEASONS = {
    "flat": [1.0] * 12,
    "winter": [1.45, 1.35, 1.1, 0.9, 0.75, 0.65, 0.65, 0.7, 0.85, 1.05, 1.25, 1.45],
    "summer_dip": [1.1, 1.1, 1.05, 1.0, 0.95, 0.8, 0.7, 0.75, 1.05, 1.15, 1.1, 1.1],
    "school": [0.9, 0.9, 0.95, 0.95, 0.9, 0.85, 0.9, 1.35, 1.5, 0.95, 0.9, 0.95],
    "flu": [1.2, 0.9, 0.6, 0.4, 0.3, 0.25, 0.25, 0.35, 1.0, 2.2, 2.5, 1.8],
}
SPEC = {
    "lab_tests": {
        "blood_count": (2400, 0.10, "summer_dip", 0.04, None),
        "hba1c": (1500, 0.14, "summer_dip", 0.04, None),
        "lipid_panel": (1100, 0.08, "summer_dip", 0.05, None),
        "vitamin_d": (700, 0.12, "winter", 0.06, None),
        "thyroid": (500, 0.06, "flat", 0.06, (41, 1.45)),    # a second analyser from month 41: more requests
    },
    "vaccine_doses": {
        "influenza": (900, 0.09, "flu", 0.06, None),
        "childhood_schedule": (1300, 0.07, "school", 0.04, None),
        "hepatitis_b": (260, 0.05, "flat", 0.08, None),
        "travel": (180, 0.10, "summer_dip", 0.08, (40, 0.6)),  # a public programme takes over part from month 40
    },
}


def build() -> pd.DataFrame:
    rng = np.random.default_rng(U.SEED + 48)
    rows = []
    for series, cats in SPEC.items():
        for cat, (level, growth, season, noise, step) in cats.items():
            for i, m in enumerate(MONTHS, 1):
                mean = level * (1 + growth) ** ((i - 1) / 12) * SEASONS[season][m.month - 1]
                if step and i >= step[0]:
                    mean *= step[1]
                rows.append({"month_index": i, "month": str(m), "series": series, "category": cat,
                             "count": int(round(mean * np.exp(rng.normal(0, noise))))})
    return pd.DataFrame(rows)


def forecasts(wide: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Three baselines made at the end of month 36 for months 37 to 48, from history only."""
    hist = wide.loc[:HISTORY]
    growth = hist.loc[HISTORY - 11:HISTORY].sum() / hist.loc[HISTORY - 23:HISTORY - 12].sum()
    future = wide.index[wide.index > HISTORY]
    last = pd.DataFrame([hist.loc[HISTORY]] * len(future), index=future)
    seasonal = wide.loc[future - 12].set_axis(future)
    return {"last value": last, "seasonal naive": seasonal, "seasonal naive x growth": seasonal * growth}


def error_table(wide: pd.DataFrame) -> pd.DataFrame:
    actual = wide.loc[wide.index > HISTORY]
    mae = pd.DataFrame({name: (f - actual).abs().mean() for name, f in forecasts(wide).items()})
    t = mae.round(0)
    t["mean actual"] = actual.mean().round(0)
    for name in mae:
        t[f"{name} %"] = (100 * mae[name] / actual.mean()).round(1)      # from unrounded values, as Lab 4.3
    return t


def main() -> None:
    df = build()
    df.to_csv(OUT, index=False, lineterminator="\n")
    print("wrote", OUT.relative_to(LABS), len(df), "rows")
    wide = df[df.series == "lab_tests"].pivot(index="month_index", columns="category", values="count")
    print("\nlab tests, vitamin_d in October, January, April and July (slide forecast-frame):")
    for first in (13, 25):
        print(f"  months {first} to {first + 11}:", [int(wide.vitamin_d[first + k]) for k in (0, 3, 6, 9)])
    print("\nlab tests: mean absolute error over months 37 to 48, forecast made at the end of month 36")
    print(error_table(wide).to_string())
    total = wide.sum(axis=1)
    print("\nnetwork total, months 1-12, 13-24, 25-36:", [int(total.loc[a:a + 11].sum()) for a in (1, 13, 25)])
    hist = wide.loc[:HISTORY]
    growth = hist.loc[25:36].sum() / hist.loc[13:24].sum()
    print("growth factor by panel (months 25-36 over 13-24):", growth.round(3).to_dict())
    f = forecasts(wide)
    for m in (37, 40, 46):
        print(f"month {m} ({MONTHS[m - 1]}): actual vitamin_d {wide.vitamin_d[m]}, last {f['last value'].vitamin_d[m]:.0f}, "
              f"seasonal {f['seasonal naive'].vitamin_d[m]:.0f}, x growth {f['seasonal naive x growth'].vitamin_d[m]:.0f}")
    vac = df[df.series == "vaccine_doses"].pivot(index="month_index", columns="category", values="count")
    print("\n(vaccine doses: computed by Lab 4.3's stretch item; not on any slide)")
    print(error_table(vac).to_string())


if __name__ == "__main__":
    main()
