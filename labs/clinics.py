"""Shared helpers for the labs of Machine Learning Foundations and Model Evaluation (SDAIA Academy, AE-201).

The case organisation is a fictional private network of 12 family clinics. Every file in data/ is synthetic and
written by prepare_data.py with a fixed seed. The model the course builds, the no-show model, ranks tomorrow's
appointments by the risk that the patient does not come, for the desk that makes reminder calls.

    import clinics as U
    raw = U.appointments()                 # the 60,000 appointments as exported
    table = U.modelling_table()            # the rows the model can score, with calendar and history features
    dev, test = U.dev_test(table)          # months 1 to 20 for all the work; months 21 to 24 stay closed
    folds = U.time_folds(dev)              # five time-ordered folds inside the development months
    pipe = U.make_pipeline(U.logistic())   # impute, encode and scale, fitted on training rows only
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):   # Windows consoles: print check marks
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 24)
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

LABS = Path(__file__).resolve().parent
DATA = LABS / "data"
REF = DATA / "reference"
ART = LABS / "artifacts"          # what a lab writes: plots, tables, notes

QUICK = os.environ.get("AE201_QUICK", "0") == "1"
MODE = "quick" if QUICK else "full"
STRICT = os.environ.get("AE201_STRICT", "0") == "1"          # solution runs: a failed check stops the run
WRITE_REF = os.environ.get("AE201_WRITE_REF", "0") == "1"    # the trainer's run that writes data/reference/
SEED = 201

START = pd.Timestamp("2024-10-01")
TARGET = "no_show"
NUMERIC = ["lead_days", "age", "distance_km", "chronic_condition", "sms_opt_in"]
LOW = ["clinic", "service", "booking_channel", "weekday"]            # few values: one column per value
HIGH = ["district", "doctor_id", "insurer"]                          # many values: rare ones are grouped
HISTORY = ["prior_visits", "prior_no_show_rate", "days_since_last"]
AFTER_VISIT = ["billed_sar", "waiting_minutes"]                      # recorded after the appointment
NOT_USED = ["sex", "nationality_group"]                              # see Lab 1.1: not justified for this purpose
AGE_BANDS = ["0-17", "18-29", "30-44", "45-64", "65+", "not recorded"]


# ---------------------------------------------------------------------------------------------------------------
# Small tools every lab uses
# ---------------------------------------------------------------------------------------------------------------

def pick(full, quick):
    """The full value, or the small one in quick mode (AE201_QUICK=1)."""
    return quick if QUICK else full


def check(ok, what: str) -> bool:
    """Print a self-check. In a solution run (AE201_STRICT=1) a failed check stops the run."""
    ok = bool(ok)
    print(("✅ " if ok else "❌ ") + what)
    if STRICT and not ok:
        raise AssertionError(what)
    return ok


def _jsonable(v):
    if isinstance(v, pd.DataFrame):
        return {"__frame__": json.loads(v.to_json(orient="split"))}
    if isinstance(v, pd.Series):
        return {"__series__": json.loads(v.to_json(orient="split"))}
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    return v


def _unjson(v):
    if isinstance(v, dict) and "__frame__" in v:
        f = v["__frame__"]
        return pd.DataFrame(f["data"], index=f["index"], columns=f["columns"])
    if isinstance(v, dict) and "__series__" in v:
        f = v["__series__"]
        return pd.Series(f["data"], index=f["index"], name=f.get("name"))
    if isinstance(v, dict):
        return {k: _unjson(x) for k, x in v.items()}
    return v


def keep(name: str, value):
    """Record a result of the full solution run as the reference for the safety nets (trainer run only)."""
    if WRITE_REF and not QUICK:
        REF.mkdir(parents=True, exist_ok=True)
        (REF / f"{name}.json").write_text(json.dumps(_jsonable(value), indent=1, ensure_ascii=False) + "\n",
                                          encoding="utf-8", newline="\n")
    return value


def reference(name: str):
    """The reference result of an exercise, for a participant who has not done it yet."""
    print(f"↪ using the reference result for {name} (data/reference/{name}.json)")
    return _unjson(json.loads((REF / f"{name}.json").read_text(encoding="utf-8")))


def save(name: str, text: str) -> Path:
    """Write a lab's output (a table, a note, a memo) to labs/artifacts/."""
    ART.mkdir(exist_ok=True)
    path = ART / name
    path.write_text(text, encoding="utf-8", newline="\n")
    print("wrote artifacts/" + name)
    return path


def js(name: str):
    """A JSON file from labs/data/."""
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def style():
    """Matplotlib with the course's defaults; returns pyplot."""
    import matplotlib
    try:
        get_ipython()  # noqa: F821  (inside a notebook: keep its backend)
    except NameError:
        matplotlib.use("Agg")       # run as a script: draw to nothing
        warnings.filterwarnings("ignore", message=".*non-interactive.*")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.figsize": (7.5, 3.6), "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
    return plt


def savefig(fig, name: str) -> None:
    ART.mkdir(exist_ok=True)
    fig.savefig(ART / name, dpi=120, bbox_inches="tight")
    print("wrote artifacts/" + name)


# ---------------------------------------------------------------------------------------------------------------
# The appointments
# ---------------------------------------------------------------------------------------------------------------

def appointments(full: bool = False) -> pd.DataFrame:
    """The appointments as exported from the booking system, one row per appointment, oldest first.

    In quick mode one patient in three is kept, so every lab runs in seconds; full=True always gives all rows."""
    df = pd.read_csv(DATA / "appointments.csv.gz", parse_dates=["booked_at", "appointment_at"])
    if QUICK and not full:
        df = df[df.patient_id.str[-1].isin(list("036"))].reset_index(drop=True)
    return df


def columns() -> pd.DataFrame:
    """The data dictionary: every column, its meaning and when its value is recorded."""
    return pd.read_csv(DATA / "columns.csv")


def cost_table() -> dict:
    """The reminder-call desk's cost table, in SAR."""
    return js("cost_table")


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Columns read from the two time stamps: all of them are known when the booking is made."""
    d = df.copy()
    d["lead_days"] = (d.appointment_at.dt.normalize() - d.booked_at.dt.normalize()).dt.days
    d["weekday"] = d.appointment_at.dt.day_name().str[:3]
    d["hour"] = d.appointment_at.dt.hour
    d["month"] = (d.appointment_at.dt.year - START.year) * 12 + d.appointment_at.dt.month - START.month + 1
    return d


def add_history(df: pd.DataFrame, weight: float = 3.0) -> pd.DataFrame:
    """Three features from each patient's EARLIER appointments only (the reference answer of Lab 1.4).

    prior_visits         how many appointments the patient had before this one
    prior_no_show_rate   share of those the patient missed, pulled towards the overall earlier rate when few
    days_since_last      days since the patient's previous appointment (empty for a first appointment)

    A patient's appointments are at least two days apart, so every earlier outcome is known the day before."""
    d = df.sort_values(["appointment_at", "appointment_id"], kind="stable")
    g = d.groupby("patient_id", sort=False)
    seen = g.cumcount()
    missed = g[TARGET].cumsum() - d[TARGET]
    overall = ((d[TARGET].cumsum() - d[TARGET]) / np.maximum(1, np.arange(len(d)))).to_numpy()
    out = df.copy()
    out["prior_visits"] = seen.reindex(df.index)
    out["prior_no_show_rate"] = ((missed + weight * overall) / (seen + weight)).round(4).reindex(df.index)
    out["days_since_last"] = d.appointment_at.dt.normalize().groupby(d.patient_id, sort=False).diff().dt.days.reindex(df.index)
    return out


def age_band(age: pd.Series) -> pd.Series:
    band = pd.cut(age, [-1, 17, 29, 44, 64, 130], labels=AGE_BANDS[:5]).astype(object)
    return band.fillna("not recorded")


def modelling_table(history: bool = True, full: bool = False) -> pd.DataFrame:
    """The rows the model can score, ready for a pipeline (the reference state most labs start from).

    Same-day bookings are left out: the call list is made the day before. Impossible ages become missing.
    Calendar features are added, and the three history features unless history=False. full=True gives every
    row in quick mode too (Lab 3.3 studies one clinic, which a third of the patients cannot show)."""
    d = add_calendar(appointments(full=full))
    if history:
        d = add_history(d)
    d = d[d.lead_days >= 1].reset_index(drop=True)
    d.loc[d.age > 110, "age"] = np.nan
    return d


def dev_test(table: pd.DataFrame):
    """Development rows (months 1 to 20) and the test rows (months 21 to 24) that stay closed until Lab 4.4."""
    return table[table.month <= 20].reset_index(drop=True), table[table.month > 20].reset_index(drop=True)


def time_folds(dev: pd.DataFrame, n: int = 5, months: int = 2):
    """Time-ordered folds: each validates on `months` months and trains on every month before them.

    With the defaults the validation blocks are months 11-12, 13-14, 15-16, 17-18 and 19-20."""
    last = int(dev.month.max())
    folds = []
    for k in range(n):
        lo = last - (n - k) * months
        folds.append((np.flatnonzero(dev.month <= lo), np.flatnonzero((dev.month > lo) & (dev.month <= lo + months))))
    return folds


def last_block(dev: pd.DataFrame, months: int = 4):
    """One time-ordered holdout: train on everything before the last `months` months, validate on those."""
    cut = int(dev.month.max()) - months
    return dev[dev.month <= cut].reset_index(drop=True), dev[dev.month > cut].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------
# Pipelines and models
# ---------------------------------------------------------------------------------------------------------------

def make_pipeline(model, numeric=None, low=None, high=None, scale: bool = True, min_frequency: int = 150):
    """The reference pipeline of Lab 1.3: every statistic is learnt by fit() on the rows it is given.

    numeric  median imputation with a missing-value flag, then scaling
    low      a missing value becomes its own category, then one column per value
    high     the same, with values seen fewer than `min_frequency` times grouped as one"""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    numeric = NUMERIC + HISTORY if numeric is None else list(numeric)
    low = LOW if low is None else list(low)
    high = HIGH if high is None else list(high)
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    fill = SimpleImputer(strategy="constant", fill_value="missing")
    parts = [("num", Pipeline(num_steps), numeric)]
    if low:
        parts.append(("low", Pipeline([("fill", fill), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), low))
    if high:
        parts.append(("high", Pipeline([("fill", fill), ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=min_frequency))]), high))
    return Pipeline([("prepare", ColumnTransformer(parts)), ("model", model)])


def frame(df: pd.DataFrame) -> pd.DataFrame:
    """The table as a pipeline wants it: text columns as plain objects with NaN for a missing value."""
    d = df.copy()
    for c in LOW + HIGH:
        if c in d:
            d[c] = d[c].astype(object).where(d[c].notna(), np.nan)
    return d


def logistic(C: float = 0.1, class_weight=None):
    """Logistic regression with an L2 penalty; a smaller C is a stronger penalty."""
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=pick(400, 200), class_weight=class_weight)


def boosted(**kw):
    """Gradient-boosted trees (LightGBM) with the course's settings; pass keywords to change one.

    One thread (n_jobs=1): with two threads LightGBM can stall inside a notebook kernel on some machines, and
    with deterministic=True the scores are the same either way."""
    from lightgbm import LGBMClassifier
    p = dict(n_estimators=pick(150, 60), learning_rate=0.05, num_leaves=15, min_child_samples=40,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
             n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1)
    p.update(kw)
    return LGBMClassifier(**p)


def fit_predict(pipe, train: pd.DataFrame, score: pd.DataFrame, target: str = TARGET) -> np.ndarray:
    """Fit a fresh copy of the pipeline on `train` and return its probabilities for `score`."""
    from sklearn.base import clone
    m = clone(pipe).fit(frame(train), train[target])
    return m.predict_proba(frame(score))[:, 1]


def oof(pipe, dev: pd.DataFrame, folds=None) -> pd.DataFrame:
    """Out-of-fold probabilities: one row per validation row of every fold, with its fold number."""
    folds = time_folds(dev) if folds is None else folds
    parts = []
    for k, (tr, va) in enumerate(folds, 1):
        p = fit_predict(pipe, dev.iloc[tr], dev.iloc[va])
        parts.append(pd.DataFrame({"row": va, "fold": k, "y": dev[TARGET].to_numpy()[va], "p": p}))
    return pd.concat(parts, ignore_index=True)


def fold_scores(pred: pd.DataFrame, metric=None) -> pd.Series:
    """One score per fold from out-of-fold predictions (average precision unless another metric is given)."""
    from sklearn.metrics import average_precision_score
    metric = average_precision_score if metric is None else metric
    return pred.groupby("fold").apply(lambda g: float(metric(g.y, g.p)), include_groups=False)


def supplied_predictions() -> pd.DataFrame:
    """Validation predictions supplied with the course (months 17 to 20), for the labs of Days 3 and 4.

    One row per appointment: the outcome, the probabilities of the regularised logistic model (p_linear), of the
    boosted model (p_boosted) and of the boosted model trained with class weights (p_weighted), and the columns
    the slices need."""
    return pd.read_csv(DATA / "validation_predictions.csv.gz", parse_dates=["appointment_at"])


# ---------------------------------------------------------------------------------------------------------------
# Decisions and costs
# ---------------------------------------------------------------------------------------------------------------

def confusion(y_true, flagged) -> dict:
    """The four counts of a yes/no decision against the truth. 'Flagged' means 'gets a reminder call'."""
    y, f = np.asarray(y_true).astype(bool), np.asarray(flagged).astype(bool)
    return {"TP": int((f & y).sum()), "FP": int((f & ~y).sum()), "FN": int((~f & y).sum()), "TN": int((~f & ~y).sum())}


def expected_cost(y_true, flagged, cost: dict | None = None) -> float:
    """Cost in SAR per 1,000 appointments of calling the flagged patients.

    Every call costs `reminder_call`. A call to a would-be no-show saves the slot with probability `call_success`;
    every other no-show loses the slot."""
    c = cost_table() if cost is None else cost
    m = confusion(y_true, flagged)
    total = ((m["TP"] + m["FP"]) * c["reminder_call"] + m["FN"] * c["slot_lost"]
             + m["TP"] * (1 - c["call_success"]) * c["slot_lost"])
    return 1000.0 * total / max(1, sum(m.values()))


# ---------------------------------------------------------------------------------------------------------------
# The two provided tests
# ---------------------------------------------------------------------------------------------------------------

def leakage_test(cv_predict, dev: pd.DataFrame, folds=None) -> bool:
    """The provided leakage test for a preparation pipeline (Lab 1.3).

    `cv_predict(table, folds)` returns one out-of-fold probability per validation row, in fold order. The test
    runs it twice: on the table, and on a copy in which half of the first fold's validation rows carry absurd
    values. A statistic computed on training rows only cannot see that change, so the predictions of the
    untouched validation rows must stay the same."""
    folds = time_folds(dev) if folds is None else folds
    va = folds[0][1]
    rng = np.random.default_rng(SEED)
    hit = rng.random(len(va)) < 0.5
    spoiled = dev.copy()
    for c in ("lead_days", "age", "distance_km"):
        spoiled[c] = spoiled[c].astype(float)
        spoiled.loc[spoiled.index[va[hit]], c] = spoiled[c].iloc[va[hit]].fillna(1.0) * 500 + 900
    a = np.asarray(cv_predict(dev, folds))[: len(va)][~hit]
    b = np.asarray(cv_predict(spoiled, folds))[: len(va)][~hit]
    worst = float(np.max(np.abs(a - b)))
    print(f"leakage test: largest change in an untouched validation prediction = {worst:.6f}")
    return worst < 1e-9


def time_travel_test(history_fn, table: pd.DataFrame | None = None) -> bool:
    """The provided time-travel test for history features (Lab 1.4).

    `history_fn(table)` returns the table with the three HISTORY columns. The test computes them twice: on the
    table, and on a copy in which every outcome from month 13 on is flipped and the last four months are cut
    off. A feature built from the past only is the same in both for every appointment before month 13."""
    t = add_calendar(appointments()) if table is None else table
    a = history_fn(t)
    future = t[t.month <= 20].copy()
    late = future.month >= 13
    future.loc[late, TARGET] = 1 - future.loc[late, TARGET]
    b = history_fn(future)
    early = (t.month < 13).to_numpy()
    ok = True
    for c in HISTORY:
        x = a.loc[early, c].to_numpy(dtype=float)
        y = b.loc[b.month < 13, c].to_numpy(dtype=float)
        same = len(x) == len(y) and bool(np.allclose(x, y, equal_nan=True, atol=1e-6))
        print(("  ✅ " if same else "  ❌ ") + f"{c}: " + ("unchanged when the future changes" if same
              else "changes when the future changes: it reads rows it cannot know yet"))
        ok = ok and same
    return ok


def saving(y_true, flagged, cost: dict | None = None) -> float:
    """SAR saved per 1,000 appointments by calling the flagged patients, against calling nobody."""
    return expected_cost(y_true, np.zeros(len(np.asarray(y_true)), dtype=bool), cost) - expected_cost(y_true, flagged, cost)


def top_share(p, share: float = 0.25) -> np.ndarray:
    """Flag the `share` of rows with the highest scores: the desk calls as many patients as it has time for."""
    p = np.asarray(p, dtype=float)
    k = int(round(share * len(p)))
    flagged = np.zeros(len(p), dtype=bool)
    flagged[np.argsort(-p, kind="stable")[:k]] = True
    return flagged


def md(df: pd.DataFrame, digits: int = 3) -> str:
    """A table as Markdown, for the notes the labs write."""
    return df.round(digits).to_markdown()


# ---------------------------------------------------------------------------------------------------------------
# Day 2: more models, the rule baseline on folds, and the table as the analyst prepared it
# ---------------------------------------------------------------------------------------------------------------

def logistic_l1(C: float = 0.1):
    """Logistic regression with an L1 penalty, which sets weak coefficients to exactly zero."""
    import sklearn
    from sklearn.linear_model import LogisticRegression
    if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8):
        return LogisticRegression(C=C, l1_ratio=1, solver="liblinear", max_iter=pick(400, 200))
    return LogisticRegression(C=C, penalty="l1", solver="liblinear", max_iter=pick(400, 200))


def forest(**kw):
    """A random forest with the course's settings."""
    from sklearn.ensemble import RandomForestClassifier
    p = dict(n_estimators=pick(200, 40), min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=SEED)
    p.update(kw)
    return RandomForestClassifier(**p)


def rule_scores(train: pd.DataFrame, score: pd.DataFrame) -> np.ndarray:
    """The rule baseline of Lab 1.2: the training no-show rate of each booking channel and lead-time band."""
    def band(d):
        return pd.cut(d.lead_days, [0, 2, 7, 14, 61], labels=["1-2", "3-7", "8-14", "15+"]).astype(str)
    rules = train.groupby([train.booking_channel, band(train)])[TARGET].mean()
    keys = pd.MultiIndex.from_arrays([score.booking_channel, band(score)])
    return rules.reindex(keys).fillna(train[TARGET].mean()).to_numpy()


def rule_oof(dev: pd.DataFrame, folds=None) -> pd.DataFrame:
    """Out-of-fold scores of the rule baseline, in the same shape as oof()."""
    folds = time_folds(dev) if folds is None else folds
    parts = [pd.DataFrame({"row": va, "fold": k, "y": dev[TARGET].to_numpy()[va],
                           "p": rule_scores(dev.iloc[tr], dev.iloc[va])}) for k, (tr, va) in enumerate(folds, 1)]
    return pd.concat(parts, ignore_index=True)


def received_table():
    """The feature table as the operations analyst's first notebook prepared it, and its list of features (Lab 2.4).

    It scores far too well. Three things are wrong with it; the lab finds them."""
    t = add_calendar(appointments())
    t["patient_no_show_rate"] = t.groupby("patient_id")[TARGET].transform("mean").round(4)
    t["patient_code"] = t.patient_id.str[1:].astype(int)
    t = t[(t.lead_days >= 1) & (t.month <= 20)].reset_index(drop=True)
    t.loc[t.age > 110, "age"] = np.nan
    features = NUMERIC + ["billed_sar", "patient_code", "patient_no_show_rate"]
    return t, features


# ---------------------------------------------------------------------------------------------------------------
# Day 3: thresholds, slices and the supplied error table
# ---------------------------------------------------------------------------------------------------------------

def break_even(cost: dict | None = None) -> float:
    """The no-show probability above which a reminder call pays for itself."""
    c = cost_table() if cost is None else cost
    return c["reminder_call"] / (c["call_success"] * c["slot_lost"])


def slice_table(pred: pd.DataFrame, by: str, p: str = "p_boosted", threshold: float | None = None) -> pd.DataFrame:
    """Errors of one model for each value of the column `by` (the reference answer of Lab 3.3).

    n, no-shows, the no-show rate, the mean predicted probability, recall (share of no-shows flagged), false
    alarms (share of attended appointments flagged) and ROC AUC inside the slice."""
    from sklearn.metrics import roc_auc_score
    t = break_even() if threshold is None else threshold
    rows = []
    for value, g in pred.groupby(by, observed=True):
        y, flagged = g[TARGET].to_numpy(), (g[p] >= t).to_numpy()
        m = confusion(y, flagged)
        rows.append({by: value, "n": len(g), "no_shows": int(y.sum()), "rate": y.mean(), "mean_p": g[p].mean(),
                     "recall": m["TP"] / max(1, m["TP"] + m["FN"]), "false_alarms": m["FP"] / max(1, m["FP"] + m["TN"]),
                     "roc_auc": roc_auc_score(y, g[p]) if 0 < y.sum() < len(y) else np.nan})
    return pd.DataFrame(rows).set_index(by)


def auc_interval(y, p, n_boot: int | None = None, seed: int = SEED) -> tuple[float, float]:
    """A 95% bootstrap interval for ROC AUC: resample the rows with replacement, score, take the percentiles."""
    from sklearn.metrics import roc_auc_score
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    n_boot = pick(500, 150) if n_boot is None else n_boot
    scores = []
    while len(scores) < n_boot:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            scores.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------------------------------------------
# Day 4: fold predictions of two models, waiting time, and the capstone datasets
# ---------------------------------------------------------------------------------------------------------------

def fold_predictions() -> pd.DataFrame:
    """Out-of-fold predictions of two models on the five time-ordered folds, supplied for Lab 4.1.

    p_baseline is the regularised logistic model, p_challenger the boosted model; both read the same features,
    the slot hour included (the change kept in Lab 3.3)."""
    return pd.read_csv(DATA / "fold_predictions.csv.gz")


WITH_HOUR = NUMERIC + HISTORY + ["hour"]


def boosted_regressor(**kw):
    """Gradient-boosted trees for a number (LightGBM), with the course's settings."""
    from lightgbm import LGBMRegressor
    p = dict(n_estimators=pick(150, 60), learning_rate=0.05, num_leaves=15, min_child_samples=40, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, random_state=SEED, n_jobs=1, deterministic=True,
             force_row_wise=True, verbose=-1)
    p.update(kw)
    return LGBMRegressor(**p)


def waiting_table() -> pd.DataFrame:
    """Attended appointments booked at least a day ahead, with the waiting time and what is known the evening
    before, including `booked_load`: how many appointments the clinic has booked ahead for that day."""
    d = add_calendar(appointments())
    ahead = d[d.lead_days >= 1]
    day = ahead.appointment_at.dt.normalize()
    load = ahead.groupby([ahead.clinic, day]).appointment_id.transform("size")
    d = ahead.assign(booked_load=load)
    d = d[d[TARGET] == 0].reset_index(drop=True)
    d.loc[d.age > 110, "age"] = np.nan
    return d


def oof_number(pipe, dev: pd.DataFrame, folds, target: str) -> pd.DataFrame:
    """Out-of-fold predictions of a regression pipeline: one row per validation row, with its fold number."""
    from sklearn.base import clone
    parts = []
    for k, (tr, va) in enumerate(folds, 1):
        m = clone(pipe).fit(frame(dev.iloc[tr]), dev[target].iloc[tr])
        parts.append(pd.DataFrame({"row": va, "fold": k, "y": dev[target].to_numpy()[va], "p": m.predict(frame(dev.iloc[va]))}))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------
# Day 3, session 4: labels coded twice. Day 4, sessions 2 and 3: challengers and a comparison in use
# ---------------------------------------------------------------------------------------------------------------

def label_audit() -> pd.DataFrame:
    """The audit sample of Lab 3.4: 600 appointments of months 17 to 20, 50 per clinic, labelled again by two coders.

    event         what the desk register and the call log show happened
    recorded      the no_show value in the export
    coder_*_old   each coder's label under the old one-line guideline ("did not attend")
    coder_*_new   each coder's label under the written guideline (a slot lost without two hours' notice)
    adjudicated   the label the written guideline gives to the event
    p_boosted     the boosted model's probability, as in the supplied predictions"""
    return pd.read_csv(DATA / "label_audit.csv")


def kappa(a, b) -> float:
    """Cohen's kappa of two coders' 0/1 labels: agreement beyond what their two rates would give by chance."""
    a, b = np.asarray(a).astype(int), np.asarray(b).astype(int)
    observed = float((a == b).mean())
    chance = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (observed - chance) / (1 - chance)


def vendor_scores() -> pd.DataFrame:
    """A fictional vendor's pretrained no-show model, scored on months 17 to 20 (Lab 4.2)."""
    return pd.read_csv(DATA / "vendor_scores.csv")


AUTO_CANDIDATES = [
    ("logistic, C = 0.1", "linear", {"C": 0.1}),
    ("logistic, C = 1", "linear", {"C": 1.0}),
    ("boosted, 7 leaves", "boosted", {"num_leaves": 7, "min_child_samples": 100}),
    ("boosted, 15 leaves", "boosted", {}),
    ("boosted, 31 leaves", "boosted", {"num_leaves": 31, "min_child_samples": 20}),
    ("random forest", "forest", {}),
]


def auto_challenger(train: pd.DataFrame, score: pd.DataFrame, max_fits: int = 6, numeric=None, seed: int = SEED):
    """A small stand-in for an automated machine learning tool (Lab 4.2), written out so that every step can be read.

    Like many such tools, it sets aside a random part of the training rows (here a fifth) as its own validation rows,
    fits candidate models of several families in a fixed order (at most `max_fits`), ranks them by average
    precision on its own validation rows and averages the best three into a blend. It returns the blend's
    probabilities for `score` and its leaderboard; `own score` is measured on its own random validation rows."""
    import time
    from sklearn.metrics import average_precision_score
    numeric = WITH_HOUR if numeric is None else list(numeric)
    rng = np.random.default_rng(seed)
    own = rng.random(len(train)) < 0.2
    fit_rows, own_rows = train[~own], train[own]
    board, preds_own, preds_score = [], {}, {}
    for name, family, kw in AUTO_CANDIDATES[:max_fits]:
        t0 = time.perf_counter()
        if family == "linear":
            pipe = make_pipeline(logistic(**kw), numeric=numeric)
        elif family == "boosted":
            pipe = make_pipeline(boosted(**kw), numeric=numeric, scale=False)
        else:
            pipe = make_pipeline(forest(n_estimators=pick(100, 40), min_samples_leaf=20), numeric=numeric, scale=False)
        m = pipe.fit(frame(fit_rows), fit_rows[TARGET])
        preds_own[name] = m.predict_proba(frame(own_rows))[:, 1]
        preds_score[name] = m.predict_proba(frame(score))[:, 1]
        board.append({"model": name, "own score": float(average_precision_score(own_rows[TARGET], preds_own[name])),
                      "seconds": time.perf_counter() - t0})
    board = pd.DataFrame(board).sort_values("own score", ascending=False).reset_index(drop=True)
    best = board.model.head(3).tolist()
    blend_own = np.mean([preds_own[b] for b in best], axis=0)
    board = pd.concat([pd.DataFrame([{"model": "blend of the best three",
                                      "own score": float(average_precision_score(own_rows[TARGET], blend_own)),
                                      "seconds": 0.0}]), board], ignore_index=True)
    board["in blend"] = board.model.isin(best)
    return np.mean([preds_score[b] for b in best], axis=0), board
