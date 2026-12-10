"""Print the figures of three teaching segments that no lab computes (trainer tool; run from labs/ in full mode).

    uv run python _tools/slide_figures.py

missing    Day 1, session 3, slide missing-flag-decision: a synthetic table of Rayhan's chronic-care desk, where one
           column's absence carries the outcome and another's does not
unseen     Day 1, session 3, slide serving-shape: columns made from tomorrow's batch against a fitted encoder
logits     Day 3, session 2, slides logit-threshold and sigmoid-softmax: a threshold on scores before the squeeze

Every number on those slides is printed here. Nothing is written to data/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rayhan as U  # noqa: E402


def missing() -> None:
    """A synthetic follow-up table: last_hba1c is absent when the patient had no test in the past year (a sign of
    loose contact with the clinic); weight_kg is absent when an intake shift skipped the scale (unrelated)."""
    rng = np.random.default_rng(U.SEED + 7)
    n = 12000
    month = rng.integers(1, 25, n)
    age = rng.normal(55, 12, n).clip(25, 90)
    lead = rng.gamma(2.0, 5.0, n)
    hba1c = rng.normal(7.4, 1.2, n)
    weight = rng.normal(82, 14, n)
    loose = rng.random(n) < 0.28                       # no test in the past year
    skipped = rng.random(n) < 0.15                     # the scale was skipped at intake
    z = -2.0 + 0.035 * lead - 0.012 * (age - 55) + 0.10 * (hba1c - 7.4) + 1.0 * loose
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    df = pd.DataFrame({"month": month, "age": age, "lead_days": lead,
                       "last_hba1c": np.where(loose, np.nan, hba1c), "weight_kg": np.where(skipped, np.nan, weight),
                       "no_show": y})
    print("== missing: synthetic chronic-care follow-ups,", n, "rows, base rate", round(y.mean(), 3))
    for col in ("last_hba1c", "weight_kg"):
        m = df[col].isna()
        p1, p0 = df.no_show[m].mean(), df.no_show[~m].mean()
        se = np.sqrt(p1 * (1 - p1) / m.sum() + p0 * (1 - p0) / (~m).sum())
        d = p1 - p0
        print(f"{col:11} missing {m.mean():.1%} ({m.sum()} rows): no-show present {p0:.3f}, missing {p1:.3f}, "
              f"difference {d:+.3f} (95% interval {d - 1.96 * se:+.3f} to {d + 1.96 * se:+.3f})")
    tr, va = df[df.month <= 18], df[df.month > 18]
    cols = ["age", "lead_days", "last_hba1c", "weight_kg"]
    for flag in (False, True):
        pipe = Pipeline([("prep", ColumnTransformer([("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=flag)), ("scale", StandardScaler())]), cols)])),
            ("model", LogisticRegression(max_iter=500))])
        pipe.fit(tr[cols], tr.no_show)
        p = pipe.predict_proba(va[cols])[:, 1]
        width = pipe[:-1].transform(va[cols].head(1)).shape[1]
        print(f"add_indicator={flag}: {width} columns, average precision on months 19 to 24 "
              f"{average_precision_score(va.no_show, p):.3f} (training months 1 to 18: {len(tr)} rows, validation {len(va)})")
    pipe = Pipeline([("prep", ColumnTransformer([("num", Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), cols)])),
        ("model", LogisticRegression(max_iter=500))]).fit(tr[cols], tr.no_show)
    names = pipe[:-1].get_feature_names_out()
    print("coefficients:", dict(zip(names, pipe[-1].coef_[0].round(3))))


def unseen() -> None:
    raw = U.appointments()
    table = U.add_calendar(raw)
    dev, _ = U.dev_test(table)
    train, val = U.last_block(dev)
    cols = ["clinic", "service", "booking_channel", "weekday"]
    print("\n== unseen: training rows", len(train), "months", train.month.min(), "to", train.month.max())
    X_train = pd.get_dummies(train[cols].astype(str))
    model = LogisticRegression(max_iter=500).fit(X_train, train.no_show)
    first_day = val.appointment_at.dt.normalize().min()
    batch = val[(val.appointment_at.dt.normalize() == first_day) & (val.clinic == "JED-1")]
    X_batch = pd.get_dummies(batch[cols].astype(str))
    print("train columns", X_train.shape[1], "| tomorrow's batch at JED-1:", len(batch), "rows,", X_batch.shape[1], "columns",
          "| day", first_day.date(), "weekday", batch.weekday.iloc[0] if len(batch) else None)
    try:
        model.predict_proba(X_batch)
    except Exception as e:  # noqa: BLE001
        print("error:", type(e).__name__, str(e).splitlines()[0][:200])
    enc = OneHotEncoder(handle_unknown="ignore").fit(train[cols].astype(str))
    print("fitted encoder: batch", enc.transform(batch[cols].astype(str)).shape)
    new = batch.head(3).copy()
    new["booking_channel"] = "kiosk"
    print("with a new channel 'kiosk':", enc.transform(new[cols].astype(str)).shape,
          "nonzero per row", np.asarray(enc.transform(new[cols].astype(str)).sum(axis=1)).ravel().tolist())
    for c in ("district", "doctor_id", "insurer"):
        seen = set(train[c].dropna())
        new_vals = val[c].dropna()[~val[c].dropna().isin(seen)]
        print(f"{c}: {new_vals.nunique()} values in months 17-20 never seen in months 1-16, on {len(new_vals)} rows")
    print("channels:", sorted(train.booking_channel.unique()), "clinics", train.clinic.nunique(),
          "services", train.service.nunique())


def logits() -> None:
    table = U.modelling_table()
    dev, _ = U.dev_test(table)
    train, val = U.last_block(dev)
    pipe = U.make_pipeline(U.logistic()).fit(U.frame(train), train[U.TARGET])
    z = pipe.decision_function(U.frame(val))
    p = pipe.predict_proba(U.frame(val))[:, 1]
    y = val[U.TARGET].to_numpy()
    be = U.break_even()
    print("\n== logits: validation months 17 to 20,", len(val), "rows; break-even", round(be, 3))
    print("decision_function: min", round(z.min(), 2), "median", round(float(np.median(z)), 2), "max", round(z.max(), 2),
          "| share below 0:", round(float((z < 0).mean()), 3))
    print("predict_proba:     min", round(p.min(), 3), "median", round(float(np.median(p)), 3), "max", round(p.max(), 3))
    print("max |sigmoid(z) - p|:", float(np.abs(1 / (1 + np.exp(-z)) - p).max()))
    for name, s in (("probability > 0.267", p > be), ("score > 0.267", z > be)):
        print(f"{name:22} calls {s.mean():.1%} of patients, saving SAR {U.saving(y, s):,.0f} per 1,000")
    print("logit of the break-even:", round(float(np.log(be / (1 - be))), 3),
          "| sigmoid(0.267) =", round(float(1 / (1 + np.exp(-be))), 3))
    idx = np.argsort(z)[[200, len(z) // 2, int(len(z) * 0.8), int(len(z) * 0.95), len(z) - 30]]
    print("five rows: score, probability, call on score, call on probability")
    for i in idx:
        print(f"  {z[i]:+.2f}  {p[i]:.3f}  {z[i] > be}  {p[i] > be}")
    # the parallel case: three outcomes of an appointment, one patient's three scores
    s = np.array([0.30, -1.20, 0.10])                  # attends, cancels ahead, does not come
    e = np.exp(s - s.max())
    print("softmax of", s.tolist(), "->", (e / e.sum()).round(3).tolist(), "| no-show score alone", s[2])


if __name__ == "__main__":
    assert not U.QUICK, "run in full mode"
    missing()
    unseen()
    logits()
