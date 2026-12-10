# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 3.3 · Errors by clinic, age band and channel
#
# Day 3 · Session 3 (Error analysis by slice) · 25 min.
#
# One score for 9,000 appointments hides the places where the model fails. You break the boosted model's errors
# down by clinic, age band and booking channel, put an interval on the weakest slices so that noise is not
# mistaken for failure, and name the worst slice and the people it affects.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.supplied_predictions()`: months 17 to 20 with `p_boosted` and the slice columns. The
# operating threshold is the break-even probability of the cost table. No model is trained here.
#
# **Tasks**
# - [ ] 1 · Overall errors at the operating threshold (4')
# - [ ] 2 · A slice table: counts, rates and ranking (7')
# - [ ] 3 · Three families of slices (5')
# - [ ] 4 · Intervals for the weakest slices (5')
# - [ ] 5 · Name the worst slice; say who is affected (4')
# - [ ] ✱ Stretch · Is the district a proxy for nationality group?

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
from sklearn.metrics import roc_auc_score

pred = U.supplied_predictions()
threshold = U.break_even()
y, p = pred.no_show.to_numpy(), pred.p_boosted.to_numpy()

# %% [markdown]
# ## 1 · Overall errors at the operating threshold (4')

# %%
m = U.confusion(y, p >= threshold)
overall = {"n": len(y), "rate": float(y.mean()), "recall": m["TP"] / (m["TP"] + m["FN"]),
           "false_alarms": m["FP"] / (m["FP"] + m["TN"]), "roc_auc": float(roc_auc_score(y, p))}
U.keep("d3_3_overall", overall)
print(f"threshold {threshold:.3f}: {m}")
print(f"recall {overall['recall']:.1%} (no-shows that get a call), false alarms {overall['false_alarms']:.1%} "
      f"(attending patients who get a call), ROC AUC {overall['roc_auc']:.3f}")

# %% [markdown]
# Two kinds of harm sit behind these numbers. A **missed no-show** costs the clinic a slot, and costs another
# patient the appointment they could have had. A **false alarm** costs the desk a call and the patient an
# unnecessary interruption. Which slices carry more of each?
#
# ## 2 · A slice table (7')
#
# ✏️ **Exercise** · Write `slice_table(pred, by)`: one row per value of the column `by`, with `n`, `no_shows`,
# `rate` (the no-show rate), `mean_p` (the mean predicted probability), `recall`, `false_alarms` and `roc_auc`
# (ROC AUC inside the slice). Use `p_boosted` and `threshold`.

# %%
def slice_table(pred: pd.DataFrame, by: str) -> pd.DataFrame:
    # BEGIN SOLUTION
    rows = []
    for value, g in pred.groupby(by, observed=True):
        yy, flagged = g.no_show.to_numpy(), (g.p_boosted >= threshold).to_numpy()
        c = U.confusion(yy, flagged)
        rows.append({by: value, "n": len(g), "no_shows": int(yy.sum()), "rate": yy.mean(), "mean_p": g.p_boosted.mean(),
                     "recall": c["TP"] / max(1, c["TP"] + c["FN"]), "false_alarms": c["FP"] / max(1, c["FP"] + c["TN"]),
                     "roc_auc": roc_auc_score(yy, g.p_boosted)})
    return pd.DataFrame(rows).set_index(by)
    # END SOLUTION


# %%
def table(by: str) -> pd.DataFrame:
    try:
        return slice_table(pred, by)
    except NotImplementedError:
        return U.slice_table(pred, by, threshold=threshold)


by_channel = table("booking_channel")
print(by_channel.round(3))
ref = U.slice_table(pred, "booking_channel", threshold=threshold)
U.check(np.allclose(by_channel[["recall", "false_alarms", "roc_auc"]], ref[["recall", "false_alarms", "roc_auc"]], atol=1e-6),
        "the slice table agrees with the reference")

# %% [markdown]
# 🔍 **Look at** `rate` next to `mean_p`: where the mean prediction is below the observed rate, the model
# under-predicts for that group. Look at `recall` next to `rate`: a group with few no-shows has a low recall for
# a good reason (few of its patients cross the threshold), so recall alone does not name a failing slice. The
# ranking inside the slice (`roc_auc`) is the fairer comparison.
#
# ## 3 · Three families of slices (5')

# %%
by_clinic, by_age = table("clinic"), table("age_band")
U.keep("d3_3_by_clinic", by_clinic); U.keep("d3_3_by_age", by_age); U.keep("d3_3_by_channel", by_channel)
print(by_clinic.round(3)); print(by_age.round(3))
errors = pd.concat([by_clinic.rename_axis("slice").assign(family="clinic"),
                    by_age.rename_axis("slice").assign(family="age band"),
                    by_channel.rename_axis("slice").assign(family="booking channel")]).reset_index()
weakest = errors.sort_values("roc_auc").head(3)
print("the three weakest slices by ROC AUC:"); print(weakest[["family", "slice", "n", "no_shows", "roc_auc"]].round(3).to_string(index=False))

# %% [markdown]
# ## 4 · Intervals for the weakest slices (5')
#
# A slice of 300 rows has a noisy score. Before calling it a failure, put an interval on it.
#
# ✏️ **Exercise** · Write `auc_interval(y, p, n_boot)`: resample the rows of the slice with replacement
# `n_boot` times (`rng.integers(0, len(y), len(y))`), compute the ROC AUC each time, and return the 2.5th and
# 97.5th percentiles. Use `rng = np.random.default_rng(U.SEED)`.

# %%
def auc_interval(y, p, n_boot: int) -> tuple[float, float]:
    # BEGIN SOLUTION
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(U.SEED)
    scores = []
    while len(scores) < n_boot:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            scores.append(roc_auc_score(y[i], p[i]))
    return tuple(float(v) for v in np.percentile(scores, [2.5, 97.5]))
    # END SOLUTION


# %%
n_boot = U.pick(500, 150)
rows = []
for _, r in weakest.iterrows():
    col = {"clinic": "clinic", "age band": "age_band", "booking channel": "booking_channel"}[r.family]
    g = pred[pred[col] == r.slice]
    try:
        lo, hi = auc_interval(g.no_show, g.p_boosted, n_boot)
    except NotImplementedError:
        lo, hi = U.auc_interval(g.no_show, g.p_boosted, n_boot)
    rows.append({"family": r.family, "slice": r.slice, "n": int(r.n), "roc_auc": r.roc_auc, "low": lo, "high": hi})
intervals = pd.DataFrame(rows)
U.keep("d3_3_intervals", intervals)
print(intervals.round(3).to_string(index=False))
print(f"overall ROC AUC: {overall['roc_auc']:.3f}")

# %% [markdown]
# 🔍 **Look at** which intervals stay below the overall score and which reach it. A slice whose interval
# contains the overall score may simply be small.
#
# ## 5 · Name the worst slice (4')
#
# ✏️ **Exercise** · Write `worst(intervals, overall_auc)`: the slice with the lowest ROC AUC among those whose
# whole interval lies below the overall ROC AUC.

# %%
def worst(intervals: pd.DataFrame, overall_auc: float) -> str:
    # BEGIN SOLUTION
    below = intervals[intervals.high < overall_auc]
    return str(below.sort_values("roc_auc").slice.iloc[0])
    # END SOLUTION


# %%
try:
    name = worst(intervals, overall["roc_auc"])
except NotImplementedError:
    name = U.reference("d3_3_worst")
U.keep("d3_3_worst", name)
w = errors[errors.slice == name].iloc[0]
print(f"worst slice: {name}. {int(w.n)} appointments, {int(w.no_shows)} no-shows, ROC AUC {w.roc_auc:.3f}, recall {w.recall:.1%}")
U.check(name == "TAF-2", "the worst slice is the clinic TAF-2")
affected = (f"At {name} the model ranks patients little better than chance (ROC AUC {w.roc_auc:.2f} against "
            f"{overall['roc_auc']:.2f} overall). The desk's calls there go to the wrong patients: no-shows are missed "
            f"and slots stay empty for the patients of one clinic, while attending patients are called for nothing.")
print(affected)
U.save("D3_3_error_table.md", "# Lab 3.3: errors of the boosted model by slice, months 17 to 20\n\n"
       + U.md(errors.set_index(["family", "slice"])) + "\n\n## Intervals for the weakest slices\n\n"
       + U.md(intervals.set_index("slice")) + "\n\n" + affected + "\n")

# %% [markdown]
# ## ✱ Stretch · Is the district a proxy for nationality group?
#
# `nationality_group` is not a feature. Could the model rebuild it from `district`? Compute, for each district,
# the share of `saudi` appointments, and compare the spread of those shares with what chance alone would give
# for districts of that size (shuffle `nationality_group` and recompute). If districts separated the groups
# strongly, every district effect the model learns would partly be a nationality effect.

# %%
share = pred.groupby("district").nationality_group.apply(lambda s: (s == "saudi").mean())
shuffled = pred.assign(g=pred.nationality_group.sample(frac=1, random_state=U.SEED).to_numpy()).groupby("district").g.apply(
    lambda s: (s == "saudi").mean())
print(f"spread of the saudi share across districts: {share.std():.3f}; with the group shuffled: {shuffled.std():.3f}")

# %% [markdown]
# ## Checkpoint
#
# 1. Front-desk bookings have the lowest recall. Is that the failing slice?
#    <details><summary>Answer</summary>Not by that evidence. Few front-desk patients miss, so few cross the
#    threshold. Inside the slice the model ranks as well as elsewhere.</details>
# 2. A slice of 120 rows has ROC AUC 0.61 with the interval 0.48 to 0.74. What do you report?
#    <details><summary>Answer</summary>That the slice is too small to judge: the interval includes both chance
#    and the overall score. Collect more rows before acting.</details>
# 3. Why report errors by age band even when no band stands out? <details><summary>Answer</summary>Because the
#    absence of a gap is a finding the model card needs, and next month's data may differ. A check that finds
#    nothing still earns its place.</details>
#
# **Carry forward.** `artifacts/D3_3_error_table.md`. Lab 3.4 starts from a supplied copy of this table.
