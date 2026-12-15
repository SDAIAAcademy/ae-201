"""Print the figures of six teaching segments that no lab computes (trainer tool; run from labs/ in full mode).

    uv run python _tools/slide_figures.py

missing    Day 1, session 3, slide missing-flag-decision: a synthetic table of the clinic network's chronic-care desk, where one
           column's absence carries the outcome and another's does not
unseen     Day 1, session 3, slide serving-shape: columns made from tomorrow's batch against a fitted encoder
ordinal    Day 1, session 3, slide ordered-categories: the rule card's lead-time band as integer codes, in its order and
           sorted as text, read by a logistic regression and by a tree
extrapolation  Day 2, session 2, slide beyond-the-range: waiting time against booked load, outside the training range
small_holdout  Day 2, session 3, slide small-holdout: one model's score on random holdouts of 300 and 3,000 rows
representativeness  Day 3, session 3, slide representative: shares of rows by month block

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
import clinics as U  # noqa: E402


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
    batch = val[(val.appointment_at.dt.normalize() == first_day) & (val.clinic == "C2-1")]
    X_batch = pd.get_dummies(batch[cols].astype(str))
    print("train columns", X_train.shape[1], "| tomorrow's batch at C2-1:", len(batch), "rows,", X_batch.shape[1], "columns",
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


def ordinal() -> None:
    """The lead-time band of the rule card (Lab 1.2) is an ordered category. Codes in its order, and the codes that
    OrdinalEncoder gives by default (categories sorted as text), read by a logistic regression and by shallow trees."""
    from sklearn.preprocessing import OrdinalEncoder
    from sklearn.tree import DecisionTreeClassifier
    order = ["1-2", "3-7", "8-14", "15+"]
    dev, _ = U.dev_test(U.modelling_table(history=False))
    train, _ = U.last_block(dev)

    def band(d):
        return pd.cut(d.lead_days, [0, 2, 7, 14, 61], labels=order).astype(str).to_frame("lead_band")

    tb = band(train)
    print(f"\n== ordinal: training months 1 to 16, {len(train)} rows")
    print("no-show rate by band:", train.groupby(tb.lead_band).no_show.mean().reindex(order).round(3).to_dict())
    one = pd.DataFrame({"lead_band": order})
    for name, enc in [("in order", OrdinalEncoder(categories=[order])), ("sorted as text", OrdinalEncoder())]:
        enc.fit(tb)
        print(f"codes {name}:", dict(zip(order, enc.transform(one).ravel().astype(int).tolist())))
        X, Q = enc.transform(tb), enc.transform(one)
        lin = LogisticRegression().fit(X, train.no_show)
        print(f"  logistic regression on the codes {name}: fitted", dict(zip(order, lin.predict_proba(Q)[:, 1].round(3).tolist())))
        for depth in (1, 2):
            tree = DecisionTreeClassifier(max_depth=depth, random_state=U.SEED).fit(X, train.no_show)
            print(f"  tree of depth {depth} on the codes {name}: fitted",
                  dict(zip(order, tree.predict_proba(Q)[:, 1].round(3).tolist())))
    oh = OneHotEncoder().fit(tb)
    lin = LogisticRegression().fit(oh.transform(tb), train.no_show)
    print("logistic regression on one-hot columns: fitted",
          dict(zip(order, lin.predict_proba(oh.transform(one))[:, 1].round(3).tolist())))


def extrapolation() -> None:
    """Waiting time against the day's booked load: fit on days with at most 10 appointments booked ahead, then ask
    both kinds of model about the busier days that the training rows never showed."""
    from sklearn.linear_model import LinearRegression
    t = U.waiting_table()
    inside = t[t.booked_load <= 10]
    X = ["booked_load"]
    lin = LinearRegression().fit(inside[X], inside.waiting_minutes)
    gb = U.boosted_regressor().fit(inside[X], inside.waiting_minutes)
    print(f"\n== extrapolation: {len(inside)} training rows with loads 1 to 10; {len(t) - len(inside)} rows above 10")
    print("load | rows | actual mean wait | linear | boosted")
    for load in [4, 8, 10, 12, 14, 16]:
        g = t[t.booked_load == load]
        q = pd.DataFrame({"booked_load": [load]})
        print(f"{load} | {len(g)} | {g.waiting_minutes.mean():.1f} | {lin.predict(q)[0]:.1f} | {gb.predict(q)[0]:.1f}")


def small_holdout() -> None:
    """How far one model's score moves between random holdouts of 300 and of 3,000 rows (no model is refitted)."""
    from sklearn.metrics import average_precision_score
    pred = U.supplied_predictions()
    rng = np.random.default_rng(U.SEED + 11)
    print("\n== small holdout: boosted model, months 17 to 20, average precision on all", len(pred), "rows:",
          round(float(average_precision_score(pred.no_show, pred.p_boosted)), 3))
    for n in (300, 3000):
        s = [average_precision_score(g.no_show, g.p_boosted)
             for g in (pred.iloc[rng.choice(len(pred), n, replace=False)] for _ in range(1000))]
        lo, hi = np.percentile(s, [5, 95])
        print(f"{n} rows: 90% of 1,000 random holdouts between {lo:.3f} and {hi:.3f}")
    # five folds of 300 rows each, repeated with ten shuffles: the mean is far steadier than one fold
    means = []
    for _ in range(200):
        idx = rng.choice(len(pred), 1500, replace=False)
        folds = np.array_split(rng.permutation(idx), 5)
        means.append(np.mean([average_precision_score(pred.no_show.iloc[f], pred.p_boosted.iloc[f]) for f in folds]))
    lo, hi = np.percentile(means, [5, 95])
    print(f"mean of five 300-row folds: 90% between {lo:.3f} and {hi:.3f}")


def representativeness() -> None:
    """Shares of rows by month block: the training months against the months of use."""
    t = U.modelling_table(full=True)
    block = pd.Series(np.where(t.month <= 16, "1-16", np.where(t.month <= 20, "17-20", "21-24")), index=t.index)
    print("\n== representativeness: share of rows by month block")
    print("booked in the app:  ", (t.booking_channel == "app").groupby(block).mean().round(3).to_dict())
    print("first appointment:  ", t.prior_visits.eq(0).groupby(block).mean().round(3).to_dict())
    print("aged 65 and over:   ", (U.age_band(t.age) == "65+").groupby(block).mean().round(3).to_dict())


if __name__ == "__main__":
    assert not U.QUICK, "run in full mode"
    missing()
    unseen()
    ordinal()
    extrapolation()
    small_holdout()
    representativeness()
