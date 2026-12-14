# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 3.3 · Errors by slice, and one fix
#
# Day 3 · Session 3 (Errors by slice, and one fix) · 25 min.
#
# One score for 9,000 appointments hides the places where the model fails. You break the boosted model's errors
# down by clinic, age band and booking channel, put an interval on the weakest slices so that noise is not
# mistaken for failure, and name the worst slice. Then you test two candidate changes one at a time and measure
# each on the slice it was aimed at **and on every other slice**.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.supplied_predictions()` (months 17 to 20 with `p_boosted` and the slice columns) and
# `U.modelling_table()`. The operating threshold is the break-even probability of the cost table.
#
# **Tasks**
# - [ ] 1 · A slice table for three families (6')
# - [ ] 2 · Intervals for the weakest slices; name the worst (6')
# - [ ] 3 · Two suspects, tested one at a time (7')
# - [ ] 4 · The effect on every slice (4')
# - [ ] 5 · The fix report: keep or drop each change (2')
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
m = U.confusion(y, p >= threshold)
overall = {"n": len(y), "rate": float(y.mean()), "recall": m["TP"] / (m["TP"] + m["FN"]),
           "false_alarms": m["FP"] / (m["FP"] + m["TN"]), "roc_auc": float(roc_auc_score(y, p))}
U.keep("d3_3_overall", overall)
print(f"threshold {threshold:.3f}: recall {overall['recall']:.1%}, false alarms {overall['false_alarms']:.1%}, "
      f"ROC AUC {overall['roc_auc']:.3f}")

# %% [markdown]
# A **missed no-show** costs the clinic a slot and another patient the appointment they could have had. A
# **false alarm** costs the desk a call and the patient an interruption. Which slices carry more of each?
#
# ## 1 · A slice table for three families (6')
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
def table_by(by: str) -> pd.DataFrame:
    try:
        return slice_table(pred, by)
    except NotImplementedError:
        return U.slice_table(pred, by, threshold=threshold)


by_clinic, by_age, by_channel = table_by("clinic"), table_by("age_band"), table_by("booking_channel")
U.keep("d3_3_by_clinic", by_clinic); U.keep("d3_3_by_age", by_age); U.keep("d3_3_by_channel", by_channel)
print(by_channel.round(3)); print(by_age.round(3)); print(by_clinic.round(3))
ref = U.slice_table(pred, "booking_channel", threshold=threshold)
U.check(np.allclose(by_channel[["recall", "false_alarms", "roc_auc"]], ref[["recall", "false_alarms", "roc_auc"]], atol=1e-6),
        "the slice table agrees with the reference")
errors = pd.concat([by_clinic.rename_axis("slice").assign(family="clinic"),
                    by_age.rename_axis("slice").assign(family="age band"),
                    by_channel.rename_axis("slice").assign(family="booking channel")]).reset_index()

# %% [markdown]
# 🔍 **Look at** `rate` next to `mean_p`: where the mean prediction is below the observed rate, the model
# under-predicts for that group. A group with few no-shows has a low recall for a good reason (few of its
# patients cross the threshold), so recall alone does not name a failing slice. The ranking inside the slice
# (`roc_auc`) is the fairer comparison.
#
# ## 2 · Intervals for the weakest slices (6')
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
for _, r in errors.sort_values("roc_auc").head(3).iterrows():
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
below = intervals[intervals.high < overall["roc_auc"]]
target = str(below.sort_values("roc_auc").slice.iloc[0])
U.keep("d3_3_worst", target)
print(f"overall ROC AUC {overall['roc_auc']:.3f}; worst slice whose whole interval lies below it: {target}")
U.check(target == "TAF-2", "the worst slice is the clinic TAF-2")

# %% [markdown]
# 🔍 **Look at** which intervals stay below the overall score and which reach it. A slice whose interval
# contains the overall score may simply be small.
#
# ## 3 · Two suspects, tested one at a time (7')
#
# - **A.** Distance is missing for most patients of this clinic (Day 1 noticed it). *Change A: fill a missing
#   distance from the median of the patient's district in the training rows.*
# - **B.** At this clinic the first and the last slots of the day are missed far more often, and the model has
#   never been given the slot hour. *Change B: add `hour` to the features.*
#
# Train on months 1 to 16, measure on months 17 to 20, one change at a time against the unchanged model.

# %%
table = U.modelling_table(full=True)       # every row, in quick mode too: the change concerns one clinic of twelve
dev, test = U.dev_test(table)
train, val = U.last_block(dev)
yv = val.no_show.to_numpy()
here = table[table.clinic == target]
print(f"{target}: distance missing for {here.distance_km.isna().mean():.0%} of rows "
      f"(elsewhere {table[table.clinic != target].distance_km.isna().mean():.0%})")
slot = pd.cut(table.hour, [0, 9, 18, 24], labels=["8-9", "10-18", "19-21"])
rates = (table.groupby([table.clinic == target, slot], observed=True).no_show.mean().unstack() * 100).round(1)
rates.index = ["other clinics", target]
U.keep("d3_3_rates_by_slot", rates)
print("no-show rate, %, by slot hour:"); print(rates)


def boosted_on(features):
    return U.make_pipeline(U.boosted(n_estimators=150), numeric=features, scale=False)


def by_slice(p: np.ndarray, by: str = "clinic") -> pd.Series:
    d = val.assign(p=p, age_band=U.age_band(val.age))
    return d.groupby(by).apply(lambda g: roc_auc_score(g.no_show, g.p), include_groups=False)


def fill_distance(train: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    out = rows.copy()
    out["distance_km"] = out.distance_km.fillna(out.district.map(train.groupby("district").distance_km.median()))
    return out


# %% [markdown]
# ✏️ **Exercise** · Write `features_with_hour()`: the list of numeric features of the unchanged model
# (`U.NUMERIC + U.HISTORY`) with `"hour"` added.

# %%
def features_with_hour() -> list[str]:
    # BEGIN SOLUTION
    return U.NUMERIC + U.HISTORY + ["hour"]
    # END SOLUTION


# %%
try:
    feats_b = features_with_hour()
except NotImplementedError:
    feats_b = U.WITH_HOUR
p0 = U.fit_predict(boosted_on(U.NUMERIC + U.HISTORY), train, val)
p_a = U.fit_predict(boosted_on(U.NUMERIC + U.HISTORY), fill_distance(train, train), fill_distance(train, val))
p_b = U.fit_predict(boosted_on(feats_b), train, val)
before, after_a, after_b = by_slice(p0), by_slice(p_a), by_slice(p_b)
for name, after in [("change A, distance from district", after_a), ("change B, slot hour", after_b)]:
    print(f"{name}: {after[target]:.3f} at {target} (was {before[target]:.3f})")
U.check(after_b[target] - before[target] > 0.08, "the slot hour repairs the ranking at the worst slice")

# %% [markdown]
# ## 4 · The effect on every slice (4')
#
# A fix aimed at one slice is finished only when you have looked at all the others.
#
# ✏️ **Exercise** · Write `effect(before, after)`: a DataFrame with the columns `before`, `after` and `change`
# (after minus before), one row per slice.

# %%
def effect(before: pd.Series, after: pd.Series) -> pd.DataFrame:
    # BEGIN SOLUTION
    return pd.DataFrame({"before": before, "after": after, "change": after - before})
    # END SOLUTION


# %%
def reference_effect(b, a):
    return pd.DataFrame({"before": b, "after": a, "change": a - b})


parts = {}
for fam in ["clinic", "age_band", "booking_channel"]:
    b, a_a, a_b = by_slice(p0, fam), by_slice(p_a, fam), by_slice(p_b, fam)
    try:
        ea, eb = effect(b, a_a), effect(b, a_b)
    except NotImplementedError:
        ea, eb = reference_effect(b, a_a), reference_effect(b, a_b)
    parts[fam] = pd.DataFrame({"before": b, "change A": ea.change, "change B": eb.change, "after B": eb.after})
every = pd.concat(parts, names=["family", "slice"])
U.keep("d3_3_effect", every.reset_index())
print(every.round(3))
summary = pd.DataFrame({"roc_auc": [roc_auc_score(yv, p0), roc_auc_score(yv, p_a), roc_auc_score(yv, p_b)],
                        "saving_top_quarter": [U.saving(yv, U.top_share(q, 0.25)) for q in (p0, p_a, p_b)]},
                       index=["unchanged", "change A: distance from district", "change B: slot hour"])
U.keep("d3_3_summary", summary)
print(summary.round(3))
worst_drop = float(every["change B"].min())
U.check(worst_drop > -0.02, f"with change B no slice loses more than 0.02 of ROC AUC (largest fall {worst_drop:+.3f})")

# %% [markdown]
# 🔍 **Look at** three things. Change A stays inside the target slice's interval: the plausible story was
# wrong, and only the measurement says so. Change B lifts the target slice a great deal and leaves the others where they were.
# And no slice pays for the fix.
#
# ## 5 · The fix report (2')

# %%
report = (f"Target: {target} (ROC AUC {before[target]:.3f} before).\n\n"
          f"- Change A, distance filled from the district: {after_a[target]:.3f} at {target} "
          f"({after_a[target] - before[target]:+.3f}). Dropped: still inside the slice's interval.\n"
          f"- Change B, slot hour added: {after_b[target]:.3f} at {target} ({after_b[target] - before[target]:+.3f}); "
          f"overall {summary.roc_auc.iloc[0]:.3f} to {summary.roc_auc.iloc[2]:.3f}; largest fall in any other slice "
          f"{worst_drop:+.3f}. Kept.\n"
          f"- Measured once, on months 17 to 20. The comparison with an interval is Day 4's work.\n")
print(report)
U.save("D3_3_error_table.md", "# Lab 3.3: errors by slice, and one fix (months 17 to 20)\n\n"
       + U.md(errors.set_index(["family", "slice"])) + "\n\n## Intervals for the weakest slices\n\n"
       + U.md(intervals.set_index("slice")) + "\n\n## The fix\n\n" + report + "\n" + U.md(every) + "\n")

# %% [markdown]
# ## ✱ Stretch · Is the district a proxy for nationality group?
#
# `nationality_group` is not a feature. Could the model rebuild it from `district`? Compare the spread of the
# `saudi` share across districts with the spread when the group is shuffled. If districts separated the groups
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
# 2. Change A looked like the obvious fix. Why test it at all? <details><summary>Answer</summary>Because obvious
#    and true are different things. Distance is constant per patient, so the history features had already
#    absorbed most of what it could tell.</details>
# 3. Change B raises the target slice by 0.2 and lowers another by 0.03. Do you ship it?
#    <details><summary>Answer</summary>Not before you know whether the 0.03 is noise (put an interval on it)
#    and who is in that slice. A fix that moves harm from one group to another is a decision for the owner, not
#    the engineer.</details>
#
# **Carry forward.** `artifacts/D3_3_error_table.md`. From Day 4 on, both models read the slot hour.
