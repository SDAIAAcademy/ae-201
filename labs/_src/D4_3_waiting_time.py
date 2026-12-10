# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 4.3 · Predict waiting time
#
# Day 4 · Session 3 (Regression in the same frame) · 25 min.
#
# Operations asks a second question of the same data: how long will a patient wait tomorrow? The target is a
# number, not a class. Everything else you built carries over: the framing, the baseline first, the pipeline,
# the time-ordered folds, the errors by slice. Only the model's last step and the metric change.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.waiting_table()`: attended appointments booked ahead, with `waiting_minutes` and the
# columns known the evening before. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · The target and its rows: attended appointments (4')
# - [ ] 2 · The median baseline: two error measures (5')
# - [ ] 3 · A linear and a boosted regressor in the pipeline (8')
# - [ ] 4 · Errors by clinic and by hour (4')
# - [ ] 5 · The results table and one line for operations (4')
# - [ ] ✱ Stretch · Predict the 80th percentile of the wait

# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/ae-201.git"
    if not Path("/content/ae-201").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/ae-201"], check=True)
    os.chdir("/content/ae-201/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("rayhan.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
import rayhan as U
from sklearn.linear_model import Ridge

table = U.waiting_table()
dev, test = U.dev_test(table)
folds = U.time_folds(dev)
TARGET = "waiting_minutes"
NUMERIC = ["hour", "booked_load", "lead_days", "age"]
LOW = ["clinic", "service", "booking_channel", "weekday"]
HIGH = ["doctor_id"]

# %% [markdown]
# ## 1 · The target and its rows (4')
#
# Framing first. **Target:** minutes between arrival and the start of the consultation. **Unit:** one attended
# appointment (a patient who did not come has no wait). **Moment:** the evening before, as for Hadir.
# `booked_load` counts the appointments the clinic has booked ahead for that day, which is known that evening.

# %%
w = dev[TARGET]
facts = U.keep("d4_3_facts", {"rows": len(dev), "mean": float(w.mean()), "median": float(w.median()),
                              "p90": float(w.quantile(0.9)), "max": float(w.max())})
print(f"{facts['rows']:,} attended appointments in the development months")
print(f"waiting time: median {facts['median']:.0f} min, mean {facts['mean']:.1f}, 90th percentile {facts['p90']:.0f}, longest {facts['max']:.0f}")
print((dev.groupby("clinic")[TARGET].median()).round(0).astype(int).to_dict())

# %% [markdown]
# 🔍 **Look at** the mean above the median: a long right tail. A few very long waits pull the mean up. That
# decides which error measure you trust.
#
# ## 2 · The median baseline and two error measures (5')
#
# ✏️ **Exercise** · Write `mae(y, pred)`, the mean absolute error, and `rmse(y, pred)`, the root of the mean
# squared error. Both are in minutes.

# %%
def mae(y, pred) -> float:
    # BEGIN SOLUTION
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(pred))))
    # END SOLUTION


def rmse(y, pred) -> float:
    # BEGIN SOLUTION
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(pred)) ** 2)))
    # END SOLUTION


# %%
try:
    mae([1, 2], [1, 3]), rmse([1, 2], [1, 3])
    my_mae, my_rmse = mae, rmse
except NotImplementedError:
    print("↪ using the reference error measures")
    my_mae = lambda y, p: float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))            # noqa: E731
    my_rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))    # noqa: E731
U.check(abs(my_mae([10, 20, 60], [20, 20, 20]) - 50 / 3) < 1e-9 and abs(my_rmse([10, 20, 60], [20, 20, 20]) - np.sqrt(1700 / 3)) < 1e-9,
        "both measures are right on three made-up waits")


def baseline_predictions(kind: str) -> pd.DataFrame:
    """Out-of-fold predictions of a baseline: the training median, overall or per clinic."""
    parts = []
    for k, (tr, va) in enumerate(folds, 1):
        t, v = dev.iloc[tr], dev.iloc[va]
        pred = (np.full(len(v), t[TARGET].median()) if kind == "overall"
                else v.clinic.map(t.groupby("clinic")[TARGET].median()).to_numpy())
        parts.append(pd.DataFrame({"row": va, "fold": k, "y": v[TARGET].to_numpy(), "p": pred}))
    return pd.concat(parts, ignore_index=True)


preds = {"median of all training rows": baseline_predictions("overall"),
         "median of the clinic": baseline_predictions("clinic")}
for name, p in preds.items():
    print(f"{name:30} MAE {my_mae(p.y, p.p):.2f} min, RMSE {my_rmse(p.y, p.p):.2f} min")

# %% [markdown]
# Why the **median** as the baseline? Because the constant that minimises the mean absolute error is the median
# (the constant that minimises the squared error is the mean). The baseline should be the best constant for the
# measure you report.
#
# ## 3 · Two regressors in the same pipeline (8')
#
# ✏️ **Exercise** · Write `cv_predict(model, scale)`: put the model in
# `U.make_pipeline(model, numeric=NUMERIC, low=LOW, high=HIGH, scale=scale)` and return its out-of-fold
# predictions with `U.oof_number(pipe, dev, folds, TARGET)`.

# %%
def cv_predict(model, scale: bool) -> pd.DataFrame:
    # BEGIN SOLUTION
    pipe = U.make_pipeline(model, numeric=NUMERIC, low=LOW, high=HIGH, scale=scale)
    return U.oof_number(pipe, dev, folds, TARGET)
    # END SOLUTION


# %%
def safe_cv(model, scale):
    try:
        return cv_predict(model, scale)
    except NotImplementedError:
        return U.oof_number(U.make_pipeline(model, numeric=NUMERIC, low=LOW, high=HIGH, scale=scale), dev, folds, TARGET)


preds["ridge regression"] = safe_cv(Ridge(alpha=1.0), True)
preds["boosted trees"] = safe_cv(U.boosted_regressor(), False)
preds["boosted trees, absolute-error objective"] = safe_cv(U.boosted_regressor(objective="l1"), False)
rows = []
for name, p in preds.items():
    per_fold = p.groupby("fold").apply(lambda g: my_mae(g.y, g.p), include_groups=False)
    rows.append({"model": name, "MAE": my_mae(p.y, p.p), "MAE spread over folds": per_fold.std(), "RMSE": my_rmse(p.y, p.p)})
results = pd.DataFrame(rows).set_index("model")
U.keep("d4_3_results", results)
print(results.round(2))
U.check(results.MAE["boosted trees"] < results.MAE["median of the clinic"] < results.MAE["median of all training rows"],
        "the boosted model beats the clinic median, which beats the overall median")

# %% [markdown]
# 🔍 **Look at** the last two rows. The usual boosted model minimises squared error, so it predicts something
# like a mean; the same trees asked to minimise absolute error predict something like a median. Which one has
# the lower MAE, and which the lower RMSE? Train for the measure you will be judged on.
#
# ## 4 · Errors by clinic and by hour (4')

# %%
best = preds["boosted trees, absolute-error objective"]
d = dev.iloc[best.row.to_numpy()].assign(error=np.abs(best.y.to_numpy() - best.p.to_numpy()))
by_clinic = d.groupby("clinic").agg(n=("error", "size"), median_wait=(TARGET, "median"), MAE=("error", "mean")).round(2)
by_hour = d.groupby(pd.cut(d.hour, [0, 9, 11, 16, 19, 24], labels=["8-9", "10-11", "12-16", "17-19", "20-21"]),
                    observed=True).agg(n=("error", "size"), median_wait=(TARGET, "median"), MAE=("error", "mean")).round(2)
U.keep("d4_3_by_clinic", by_clinic)
print(by_clinic); print(by_hour)

# %% [markdown]
# 🔍 **Look at** where the error is largest. It follows the wait itself: where patients wait longest, the
# prediction is least certain. An error of 6 minutes means something different at a clinic whose median wait is
# 9 minutes than at one whose median is 22.
#
# ## 5 · The results table and one line for operations (4')

# %%
b, m = results.loc["median of the clinic"], results.loc["boosted trees, absolute-error objective"]
line = (f"Knowing only the clinic, the wait is predicted to within {b.MAE:.1f} minutes on average. The model, "
        f"which also reads the hour, the day's bookings, the service and the doctor, is within {m.MAE:.1f} minutes: "
        f"{(1 - m.MAE / b.MAE):.0%} less error. Most of what remains is what happens on the day, which nothing "
        f"known the evening before can tell.")
print(line)
U.save("D4_3_waiting_time.md", "# Lab 4.3: waiting time, five time-ordered folds, errors in minutes\n\n" + U.md(results, 2)
       + "\n\n" + line + "\n\n" + U.md(by_clinic, 2) + "\n")

# %% [markdown]
# ## ✱ Stretch · The 80th percentile
#
# A patient is better served by "you will wait less than X minutes, four times in five" than by an average.
# Fit `U.boosted_regressor(objective="quantile", alpha=0.8)` and check, on the validation rows, what share of
# actual waits fall below the prediction. It should be close to 80%.
#
# ## ✱ Stretch · A monthly forecast per vaccine group
#
# `data/monthly_counts.csv` holds the doses the clinics gave each month for 48 months, per vaccine group
# (`series == "vaccine_doses"`). Operations wants months 37 to 48, forecast at the end of month 36.
#
# ✏️ **Exercise** · Write `forecast_errors(wide)`. `wide` has one row per `month_index` and one column per
# group. Using months 1 to 36 only, forecast months 37 to 48 three ways: the **last value** (month 36), the
# **seasonal naive** (the same month a year earlier) and the **seasonal naive × growth** (the seasonal naive
# times the sum of months 25 to 36 divided by the sum of months 13 to 24). Return a table with one row per group
# and, for each method, the mean absolute error as a percentage of the group's mean over months 37 to 48.

# %%
monthly = pd.read_csv(U.DATA / "monthly_counts.csv")
doses = monthly[monthly.series == "vaccine_doses"].pivot(index="month_index", columns="category", values="count")


def forecast_errors(wide: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    hist, future = wide.loc[:36], wide.loc[37:]
    seasonal = wide.loc[future.index - 12].set_axis(future.index)
    growth = hist.loc[25:36].sum() / hist.loc[13:24].sum()
    methods = {"last value": pd.DataFrame([hist.loc[36]] * len(future), index=future.index),
               "seasonal naive": seasonal, "seasonal naive x growth": seasonal * growth}
    return pd.DataFrame({name: 100 * (f - future).abs().mean() / future.mean() for name, f in methods.items()})
    # END SOLUTION


# %%
try:
    errors = forecast_errors(doses)
except NotImplementedError:
    errors = U.reference("d4_3_forecast")
U.keep("d4_3_forecast", errors.round(2))
print(errors.round(1))
winner = errors.idxmin(axis=1)
U.check(winner["influenza"] != "last value" and errors.loc["influenza", "last value"] > 30,
        "the last value cannot follow the influenza season")
U.check(errors.min(axis=1).idxmax() == "travel", "travel is the group no baseline follows")

# %% [markdown]
# 🔍 **Look at** which method wins in each group. A strong season needs the seasonal naive; a flat series is
# served as well by the last value; one group is badly forecast by every method. Plot that group's 48 months:
# what happened in its last year that no baseline built from the past could know?

# %% [markdown]
# ## Checkpoint
#
# 1. Why are no-shows not in this table with a wait of zero? <details><summary>Answer</summary>A patient who did
#    not come did not wait zero minutes; the wait does not exist. The unit is the attended appointment.</details>
# 2. The RMSE is much larger than the MAE. What does that say? <details><summary>Answer</summary>Some errors
#    are very large: squaring gives them weight. The long right tail of waits shows up in the RMSE.</details>
# 3. Could tomorrow's waiting-time prediction be a feature of Hadir? <details><summary>Answer</summary>Yes: it is
#    made the evening before from columns known then. The recorded `waiting_minutes` could not, because it is
#    written after the patient arrives.</details>
#
# **Carry forward.** `artifacts/D4_3_waiting_time.md`. The frame is the same for any target: unit, moment,
# baseline, pipeline, folds, slices.
