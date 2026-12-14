# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 1.4 · Three history features and a parity test
#
# Day 1 · Session 4 (Time, history and one implementation) · 25 min.
#
# A patient who missed appointments before is likelier to miss the next one. You turn that into three features,
# each computed only from appointments that happened before the one being scored, and you prove it with a
# provided time-travel test. Then you measure what the features are worth.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.appointments()`, the export with its two time stamps. Nothing from Labs 1.1 to 1.3.
#
# **Tasks**
# - [ ] 1 · Calendar features from the two time stamps (3')
# - [ ] 2 · The tempting feature and the time-travel test (3')
# - [ ] 3 · Prior visits and days since the last visit (5')
# - [ ] 4 · Prior no-show rate: past only, smoothed (6')
# - [ ] 5 · Pass the test and measure the gain (3')
# - [ ] 6 · One feature, two implementations: a parity test (5')
# - [ ] ✱ Stretch · A lag feature: missed the previous appointment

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
    while not Path("clinics.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
import clinics as U
from sklearn.metrics import average_precision_score

raw = U.appointments()

# %% [markdown]
# ## 1 · Calendar features (3')
#
# ✏️ **Exercise** · Write `calendar(raw)`: a copy with `lead_days` (whole days between the booking date and the
# appointment date), `weekday` (three letters, `"Sun"`), `hour` and `month` (1 for October 2024, 24 for
# September 2026).

# %%
def calendar(raw: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    d = raw.copy()
    d["lead_days"] = (d.appointment_at.dt.normalize() - d.booked_at.dt.normalize()).dt.days
    d["weekday"] = d.appointment_at.dt.day_name().str[:3]
    d["hour"] = d.appointment_at.dt.hour
    d["month"] = (d.appointment_at.dt.year - 2024) * 12 + d.appointment_at.dt.month - 9
    return d
    # END SOLUTION


# %%
try:
    t = calendar(raw)
except NotImplementedError:
    print("↪ using the reference calendar features (U.add_calendar)")
    t = U.add_calendar(raw)
ref = U.add_calendar(raw)
U.check(all((t[c] == ref[c]).all() for c in ["lead_days", "weekday", "hour", "month"]), "the four calendar columns are right")
print(t[["booked_at", "appointment_at", "lead_days", "weekday", "hour", "month"]].head(3).to_string(index=False))

# %% [markdown]
# All four are known when the booking is made. Now the patient's past.
#
# ## 2 · The tempting feature (3')
#
# One line gives every row its patient's no-show rate. Run the provided test on it. The test recomputes the
# features after changing the future (it flips every outcome from month 13 on and cuts the last months off)
# and compares the values of the appointments before month 13.

# %%
def tempting(t: pd.DataFrame) -> pd.DataFrame:
    d = t.copy()
    g = d.groupby("patient_id").no_show
    d["prior_visits"] = g.transform("size") - 1                # every other appointment, later ones included
    d["prior_no_show_rate"] = g.transform("mean")              # the patient's rate over ALL rows, this one included
    d["days_since_last"] = d.appointment_at.dt.normalize().groupby(d.patient_id).diff().dt.days
    return d


tempting_passes = U.time_travel_test(tempting, t)
U.check(not tempting_passes, "the tempting feature fails: it reads appointments that have not happened yet")

# %% [markdown]
# The rate "of the patient" contains the outcome of the appointment being scored, and of every later one.
#
# ## 3 · `prior_visits` and `days_since_last` (5')
#
# ✏️ **Exercise** · Write `visits_and_gap(t)`: a copy of `t` with `prior_visits`, the number of the patient's
# appointments before this one, and `days_since_last`, the days since the patient's previous appointment
# (whole days between the two dates; missing for a first appointment). Sort by time inside each patient; return the rows in their original order.

# %%
def visits_and_gap(t: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    d = t.sort_values(["appointment_at", "appointment_id"])
    g = d.groupby("patient_id", sort=False)
    out = t.copy()
    out["prior_visits"] = g.cumcount().reindex(t.index)
    out["days_since_last"] = d.appointment_at.dt.normalize().groupby(d.patient_id, sort=False).diff().dt.days.reindex(t.index)
    return out
    # END SOLUTION


# %% [markdown]
# ## 4 · `prior_no_show_rate`, past only and smoothed (6')
#
# A patient with one earlier appointment, missed, has a raw rate of 100%. That is one observation, not a habit.
# Smooth it: `(missed + w × overall) / (seen + w)`, where `overall` is the no-show rate of all *earlier*
# appointments in the table and `w = 3`.
#
# ✏️ **Exercise** · Write `prior_rate(t, w=3.0)`: a Series aligned with `t`. Use cumulative sums and subtract
# the row's own outcome, so that nothing from the row itself or from later rows is counted.

# %%
def prior_rate(t: pd.DataFrame, w: float = 3.0) -> pd.Series:
    # BEGIN SOLUTION
    d = t.sort_values(["appointment_at", "appointment_id"])
    g = d.groupby("patient_id", sort=False).no_show
    seen = g.cumcount()
    missed = g.cumsum() - d.no_show
    overall = (d.no_show.cumsum() - d.no_show) / np.maximum(1, np.arange(len(d)))
    return ((missed + w * overall) / (seen + w)).round(4).reindex(t.index)
    # END SOLUTION


# %%
def my_history(t: pd.DataFrame) -> pd.DataFrame:
    d = visits_and_gap(t)
    d["prior_no_show_rate"] = prior_rate(t)
    return d


try:
    h = my_history(t)
    history_fn = my_history
except NotImplementedError:
    print("↪ using the reference history features (U.add_history)")
    h, history_fn = U.add_history(t), U.add_history
one = h[h.patient_id == h.patient_id.value_counts().index[0]].sort_values("appointment_at")
print(one[["appointment_at", "no_show", "prior_visits", "prior_no_show_rate", "days_since_last"]].head(6).to_string(index=False))
ref = U.add_history(t)
U.check(np.allclose(h.prior_no_show_rate, ref.prior_no_show_rate, atol=1e-3) and (h.prior_visits == ref.prior_visits).all(),
        "the three features agree with the reference")

# %% [markdown]
# 🔍 **Look at** the patient printed above: each row's rate uses the rows above it only.
#
# ## 5 · The test, and the gain (3')

# %%
passes = U.time_travel_test(history_fn, t)
U.check(passes, "the history features pass the time-travel test")

table = h[h.lead_days >= 1].reset_index(drop=True)
table.loc[table.age > 110, "age"] = np.nan
dev, test = U.dev_test(table)
folds = U.time_folds(dev)
without = U.fold_scores(U.oof(U.make_pipeline(U.logistic(), numeric=U.NUMERIC), dev, folds))
with_h = U.fold_scores(U.oof(U.make_pipeline(U.logistic(), numeric=U.NUMERIC + U.HISTORY), dev, folds))
gain = pd.DataFrame({"booking columns": without, "with history": with_h})
gain["difference"] = gain["with history"] - gain["booking columns"]
U.keep("d1_4_gain", gain)
print(gain.round(3))
print(f"mean average precision: {without.mean():.3f} without history, {with_h.mean():.3f} with; "
      f"first appointments: {(dev.prior_visits == 0).mean():.0%} of development rows")
U.check((gain.difference > 0).all(), "history helps in every fold")
U.save("D1_4_history.md", "# Lab 1.4: what three history features are worth (average precision per fold)\n\n"
       + U.md(gain) + "\n\nTime-travel test: passed.\n")

# %% [markdown]
# 🔍 **Look at** the difference column: it is positive in every fold. Which fold gains least, and why might the
# earliest folds have less history to use?

# %% [markdown]
# ## 6 · One feature, two implementations (5')
#
# The booking app that will call the model computes its own inputs. Its developers wrote two of them again.
# `lead_days` counts whole 24-hour periods between the booking moment and the appointment moment; your training
# code counts calendar days. `prior_no_show_rate` is sent as a percentage, as the app's screens show it. Each
# looks right on its own. When training and serving compute a feature differently, the model meets inputs it
# never learned from: **train-serve skew**.
#
# ✏️ **Exercise** · Write `parity(ours, theirs)`: given the two versions of a column for the same rows, return
# the share of rows where they differ and the mean difference (theirs minus ours).

# %%
def serving_inputs(rows: pd.DataFrame) -> pd.DataFrame:
    """The booking app's versions of two inputs: completed 24-hour periods, and the rate as a percentage."""
    return rows.assign(lead_days=(rows.appointment_at - rows.booked_at).dt.days,
                       prior_no_show_rate=100 * rows.prior_no_show_rate)


def parity(ours: pd.Series, theirs: pd.Series) -> tuple[float, float]:
    # BEGIN SOLUTION
    return float((ours != theirs).mean()), float((theirs - ours).mean())
    # END SOLUTION


# %%
train, hold = U.last_block(dev)
served = serving_inputs(hold)
pipe = U.make_pipeline(U.logistic(), numeric=U.NUMERIC + U.HISTORY).fit(U.frame(train), train.no_show)
p_same = pipe.predict_proba(U.frame(hold))[:, 1]
skew = {"ap_same": float(average_precision_score(hold.no_show, p_same)), "called_same": float((p_same >= 0.267).mean())}
for col, key in [("lead_days", "lead"), ("prior_no_show_rate", "rate")]:
    ours, theirs = hold[col].reset_index(drop=True), served[col].reset_index(drop=True)
    try:
        differ, shift = parity(ours, theirs)
    except NotImplementedError:
        differ, shift = float((ours != theirs).mean()), float((theirs - ours).mean())
    p = pipe.predict_proba(U.frame(hold.assign(**{col: theirs.to_numpy()})))[:, 1]
    skew.update({f"{key}_differ": differ, f"{key}_shift": shift,
                 f"{key}_ap": float(average_precision_score(hold.no_show, p)), f"{key}_called": float((p >= 0.267).mean())})
skew = U.keep("d1_4_skew", skew)
print(f"training version of both inputs: average precision {skew['ap_same']:.3f}, {skew['called_same']:.0%} above 0.267")
for key, name in [("lead", "lead_days"), ("rate", "prior_no_show_rate")]:
    print(f"app's {name:<19} differs on {skew[key + '_differ']:.0%} of rows (mean {skew[key + '_shift']:+.2f}); "
          f"average precision {skew[key + '_ap']:.3f}, {skew[key + '_called']:.0%} above 0.267")
U.check(skew["lead_differ"] > 0.3 and skew["rate_ap"] < skew["ap_same"] - 0.1,
        "both app versions disagree with training; the percentage wrecks the ranking")

# %% [markdown]
# 🔍 **Look at** the two losses. Half the rows differ by a day and the score barely moves; every row differs
# by a factor of 100 and every patient is called. Neither would show in validation, which used your version on
# both sides. The repair is one implementation that training and serving both call (the fitted
# pipeline, or one shared function), and a parity test like this one on a sample of real requests before
# release and every month after.

# %% [markdown]
# ## ✱ Stretch · A lag feature
#
# Add `missed_last`: 1 when the patient's previous appointment was a no-show, 0 when it was attended, missing for
# a first appointment (`groupby("patient_id").no_show.shift(1)` after sorting by time). Run the time-travel test
# on it and measure whether it adds anything on top of `prior_no_show_rate`.

# %% [markdown]
# ## Checkpoint
#
# 1. Why subtract the row's own outcome from the cumulative sum? <details><summary>Answer</summary>A cumulative
#    sum up to and including the row contains the answer for that row. The feature must stop one row
#    earlier.</details>
# 2. The table has an appointment the day before the one being scored. May its outcome be used?
#    <details><summary>Answer</summary>Only if it is known when the call list is made. In this export a patient's
#    appointments are at least two days apart, so every earlier outcome is known; in a real system you would
#    compare time stamps, not row order.</details>
# 3. A patient has no earlier appointment. What does the model see? <details><summary>Answer</summary>Zero prior
#    visits, the overall earlier rate as the smoothed rate, and a missing gap, which the pipeline fills and
#    flags.</details>
#
# **Carry forward.** `U.modelling_table()` carries these three features from now on. `artifacts/D1_4_history.md`.
# The parity test returns in the review of Lab 4.4.
