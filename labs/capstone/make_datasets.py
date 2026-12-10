"""Write the three synthetic capstone datasets and datasets.json (fixed seeds; the same bytes on every run).

    uv run python capstone/make_datasets.py        # from labs/

The three organisations are fictional and no row describes a real person. Each table has what the course
taught you to look for: entities that repeat, a time column, a change part of the way through, missing values
that are not missing at random, one column recorded after the outcome and one aggregate that reads the future.
Which columns those are is for you to find; the trainer's key is in solutions/answer_key.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
START = pd.Timestamp("2025-01-01")
DAYS = 540

SPECS = {
    "wadi_renewals": dict(
        seed=2011, rows=12000, entities=4200, organisation="Wadi Fitness Clubs, a fictional chain of nine gyms",
        question="Which memberships that end next month will not be renewed?",
        decision="A retention call with an offer costs SAR 25 and keeps a member who would have left one time in "
                 "four; a lapsed membership loses SAR 600. The team can call a fifth of expiring memberships.",
        entity="member_id", prefix="M", time="period_end", target="lapsed", rate=0.24,
        sites=("club", ["WADI-" + c for c in "ABCDEFGHI"]),
        cats={"plan": ["monthly", "quarterly", "annual", "student"], "joined_channel": ["walk_in", "app", "referral", "corporate"],
              "payment_method": ["card", "direct_debit", "cash"]},
        nums={"tenure_months": (1, 60), "visits_last_30d": (0, 26), "visits_prev_30d": (0, 26), "age": (16, 70),
              "price_sar": (120, 480), "complaints_90d": (0, 4)},
        driver="visits_last_30d", driver_sign=-1, missing="age", post="exit_survey_score", aggregate="member_lapse_rate"),
    "jisr_retests": dict(
        seed=2012, rows=11000, entities=6500, organisation="Jisr Vehicle Inspection Centres, a fictional operator of seven centres",
        question="Which vehicles booked for inspection next week will fail and need a retest?",
        decision="A pre-inspection checklist sent by a clerk costs SAR 8 and prevents a failure one time in five; a "
                 "failed inspection costs the centre SAR 90 in lane time. Clerks can reach a third of bookings.",
        entity="vehicle_id", prefix="V", time="inspection_date", target="failed", rate=0.21,
        sites=("centre", ["JISR-" + str(i) for i in range(1, 8)]),
        cats={"vehicle_type": ["sedan", "suv", "pickup", "van", "truck"], "fuel": ["petrol", "diesel", "hybrid"],
              "owner_type": ["private", "fleet", "taxi"]},
        nums={"vehicle_age_years": (1, 25), "mileage_thousand_km": (5, 420), "days_since_last_inspection": (30, 900),
              "previous_failures": (0, 5), "booking_lead_days": (0, 30), "tyres_age_years": (0, 9)},
        driver="vehicle_age_years", driver_sign=1, missing="mileage_thousand_km", post="retest_fee_sar", aggregate="vehicle_fail_rate"),
    "itqan_completions": dict(
        seed=2013, rows=10000, entities=5200, organisation="Dar Al-Itqan Training Institute, a fictional provider of short professional courses",
        question="Which enrolments starting next month will be dropped before the course ends?",
        decision="A call from an adviser costs SAR 30 and keeps a learner who would have dropped one time in three; "
                 "a dropped enrolment loses SAR 900 in fees and a seat. Advisers can call a quarter of enrolments.",
        entity="learner_id", prefix="L", time="start_date", target="dropped", rate=0.19,
        sites=("branch", ["ITQAN-RYD", "ITQAN-JED", "ITQAN-DMM", "ITQAN-ABH", "ITQAN-ONLINE"]),
        cats={"course_area": ["data", "management", "language", "finance", "design"], "delivery": ["in_person", "online", "blended"],
              "sponsor": ["self", "employer", "scholarship"]},
        nums={"course_weeks": (2, 16), "placement_score": (20, 100), "prior_courses": (0, 9), "age": (18, 58),
              "fee_sar": (600, 4800), "commute_km": (1, 60)},
        driver="placement_score", driver_sign=-1, missing="placement_score", post="certificate_issued", aggregate="learner_drop_rate"),
}


def make(key: str) -> pd.DataFrame:
    s = SPECS[key]
    rng = np.random.default_rng(s["seed"])
    n, m = s["rows"], s["entities"]
    weight = rng.gamma(0.8, 1.0, m)
    ent = rng.choice(m, n, p=weight / weight.sum())
    habit = rng.normal(0, 1.1, m)
    day = np.sort(rng.integers(0, DAYS, n))
    t = day / DAYS
    site_name, sites = s["sites"]
    ent_site = rng.integers(0, len(sites), m)
    site_effect = rng.normal(0, 0.25, len(sites))
    cols = {s["entity"]: [f"{s['prefix']}{50000 + e}" for e in ent], s["time"]: START + pd.to_timedelta(day, unit="D"),
            site_name: np.array(sites, dtype=object)[ent_site[ent]]}
    z = habit[ent] + site_effect[ent_site[ent]] + 0.4 * t
    for j, (name, values) in enumerate(s["cats"].items()):
        entity_level = j == 1                                   # one category belongs to the entity, the others to the row
        idx = rng.integers(0, len(values), m)[ent] if entity_level else rng.integers(0, len(values), n)
        effect = rng.normal(0, 0.35, len(values))
        cols[name] = np.array(values, dtype=object)[idx]
        z = z + effect[idx]
        if j == 0:                                              # the change: one category's effect reverses late
            z = z + np.where((idx == 0) & (t > 0.6), 0.9, 0.0) - np.where((idx == 0) & (t <= 0.6), 0.4, 0.0)
    for name, (lo, hi) in s["nums"].items():
        x = lo + (hi - lo) * rng.beta(1.6, 2.4, n)
        coef = rng.normal(0, 0.25)
        if name == s["driver"]:
            coef = 1.1 * s["driver_sign"]
        z = z + coef * (x - x.mean()) / x.std()
        cols[name] = np.round(x).astype(float) if hi > 30 else np.round(x)
    z = z - z.mean()
    lo, hi = -6.0, 6.0
    for _ in range(40):                                         # shift the scores so that the rate is the one asked for
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(-(z + mid)))).mean() < s["rate"] else (lo, mid)
    y = (rng.random(n) < 1 / (1 + np.exp(-(z + lo)))).astype(int)
    df = pd.DataFrame(cols)
    miss = rng.random(n) < np.where(ent_site[ent] == 0, 0.55, 0.06)   # one site hardly records this column
    df.loc[miss, s["missing"]] = np.nan
    df[s["target"]] = y
    post = np.where(y == 1, rng.integers(1, 6, n), 0) if key != "itqan_completions" else np.where(y == 1, 0, (rng.random(n) < 0.93).astype(int))
    if key == "jisr_retests":
        post = np.where(y == 1, np.where(rng.random(n) < 0.95, 45, 0), 0)
    df[s["post"]] = post
    df[s["aggregate"]] = df.groupby(s["entity"])[s["target"]].transform("mean").round(3)
    df.insert(0, "row_id", [f"{s['prefix']}R{100000 + i}" for i in range(n)])
    return df


def main() -> None:
    index = {}
    for key, s in SPECS.items():
        df = make(key)
        df.to_csv(HERE / f"{key}.csv", index=False, lineterminator="\n", date_format="%Y-%m-%d")
        index[key] = {"organisation": s["organisation"], "question": s["question"], "decision": s["decision"],
                      "file": f"{key}.csv", "rows": len(df), "target": s["target"], "entity": s["entity"], "time": s["time"]}
        print(f"{key}: {len(df):,} rows, {df[s['entity']].nunique():,} entities, rate {df[s['target']].mean():.3f}")
    (HERE / "datasets.json").write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
