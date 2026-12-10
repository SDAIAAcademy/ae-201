# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 3.4 · One change, every slice
#
# Day 3 · Session 4 (Fixing one failure) · 25 min.
#
# The error table names a clinic where the model fails. You write a hypothesis, test two candidate changes one
# at a time against the unchanged model, and measure each on the slice it was aimed at **and on every other
# slice**. One change is kept; one is dropped, with the numbers that say why.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `data/slice_errors.csv` (the supplied error table) and `U.modelling_table()`. Nothing from
# Lab 3.3.
#
# **Tasks**
# - [ ] 1 · Read the supplied error table; write a hypothesis (4')
# - [ ] 2 · Change A: fill missing distance from the district (6')
# - [ ] 3 · Change B: give the model the slot hour (6')
# - [ ] 4 · The effect on every slice (5')
# - [ ] 5 · The fix report: keep or drop each change (4')
# - [ ] ✱ Stretch · Recent months weighted more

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

errors = U.supplied_errors()
table = U.modelling_table(full=True)       # every row, in quick mode too: the lab is about one clinic of twelve
dev, test = U.dev_test(table)
train, val = U.last_block(dev)             # train on months 1 to 16, measure on months 17 to 20
y = val.no_show.to_numpy()


def boosted_on(features):
    return U.make_pipeline(U.boosted(n_estimators=150), numeric=features, scale=False)


def by_slice(p: np.ndarray, by: str = "clinic") -> pd.Series:
    """ROC AUC of the predictions p inside each value of a column of the validation rows."""
    d = val.assign(p=p, age_band=U.age_band(val.age))
    return d.groupby(by).apply(lambda g: roc_auc_score(g.no_show, g.p), include_groups=False)


# %% [markdown]
# ## 1 · The error table and a hypothesis (4')
#
# ✏️ **Exercise** · Write `worst_slice(errors)`: the `slice` with the lowest `roc_auc` in the supplied table.

# %%
def worst_slice(errors: pd.DataFrame) -> str:
    # BEGIN SOLUTION
    return str(errors.sort_values("roc_auc").slice.iloc[0])
    # END SOLUTION


# %%
try:
    target = worst_slice(errors)
except NotImplementedError:
    target = "TAF-2"
print(errors.sort_values("roc_auc").head(4).round(3).to_string(index=False))
U.check(target == "TAF-2", "the worst slice in the supplied table is the clinic TAF-2")
here = table[table.clinic == target]
print(f"\n{target}: distance missing for {here.distance_km.isna().mean():.0%} of rows (elsewhere "
      f"{table[table.clinic != target].distance_km.isna().mean():.0%})")
slot = pd.cut(table.hour, [0, 9, 18, 24], labels=["8-9", "10-18", "19-21"])
rates = (table.groupby([table.clinic == target, slot], observed=True).no_show.mean().unstack() * 100).round(1)
rates.index = ["other clinics", target]
U.keep("d3_4_rates_by_slot", rates)
print("no-show rate, %, by slot hour:"); print(rates)

# %% [markdown]
# Two candidate explanations, from two things you can see:
#
# - **A.** Distance is missing for most patients of this clinic. Perhaps the model lacks the one column that
#   matters there. *Change A: fill a missing distance from the patient's district.*
# - **B.** At this clinic the first and the last slots of the day are missed far more often, and the model has
#   never been given the slot hour. *Change B: add `hour` to the features.*
#
# Test them one at a time. First, the unchanged model.

# %%
p0 = U.fit_predict(boosted_on(U.NUMERIC + U.HISTORY), train, val)
before = by_slice(p0)
print(f"unchanged model: ROC AUC {roc_auc_score(y, p0):.3f} overall, {before[target]:.3f} at {target}")

# %% [markdown]
# ## 2 · Change A: fill missing distance from the district (6')
#
# ✏️ **Exercise** · Write `fill_distance(train, rows)`: a copy of `rows` in which a missing `distance_km` is
# replaced by the median distance of the same `district` **in the training rows**. A district with no known
# distance in training stays missing (the pipeline will impute it).

# %%
def fill_distance(train: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    medians = train.groupby("district").distance_km.median()
    out = rows.copy()
    out["distance_km"] = out.distance_km.fillna(out.district.map(medians))
    return out
    # END SOLUTION


# %%
def reference_fill(train, rows):
    out = rows.copy()
    out["distance_km"] = out.distance_km.fillna(out.district.map(train.groupby("district").distance_km.median()))
    return out


try:
    train_a, val_a = fill_distance(train, train), fill_distance(train, val)
except NotImplementedError:
    print("↪ using the reference fill")
    train_a, val_a = reference_fill(train, train), reference_fill(train, val)
print(f"distance still missing at {target} after the fill: {val_a[val_a.clinic == target].distance_km.isna().mean():.0%}")
p_a = U.fit_predict(boosted_on(U.NUMERIC + U.HISTORY), train_a, val_a)
after_a = by_slice(p_a)
print(f"change A: ROC AUC {roc_auc_score(y, p_a):.3f} overall, {after_a[target]:.3f} at {target} (was {before[target]:.3f})")

# %% [markdown]
# ## 3 · Change B: give the model the slot hour (6')
#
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
p_b = U.fit_predict(boosted_on(feats_b), train, val)
after_b = by_slice(p_b)
print(f"change B: ROC AUC {roc_auc_score(y, p_b):.3f} overall, {after_b[target]:.3f} at {target} (was {before[target]:.3f})")
U.check(after_b[target] - before[target] > 0.08, "the slot hour repairs the ranking at the worst slice")

# %% [markdown]
# ## 4 · The effect on every slice (5')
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
U.keep("d3_4_effect", every.reset_index())
print(every.round(3))
flag0, flag_b = U.top_share(p0, 0.25), U.top_share(p_b, 0.25)
summary = pd.DataFrame({"roc_auc": [roc_auc_score(y, p0), roc_auc_score(y, p_a), roc_auc_score(y, p_b)],
                        "saving_top_quarter": [U.saving(y, flag0), U.saving(y, U.top_share(p_a, 0.25)), U.saving(y, flag_b)]},
                       index=["unchanged", "change A: distance from district", "change B: slot hour"])
U.keep("d3_4_summary", summary)
print(summary.round(3))
worst_drop = float(every["change B"].min())
U.check(worst_drop > -0.02, f"with change B no slice loses more than 0.02 of ROC AUC (largest fall {worst_drop:+.3f})")

# %% [markdown]
# 🔍 **Look at** three things. Change A barely moves the target slice: the plausible story was wrong, and only
# the measurement says so. Change B lifts the target slice a great deal and leaves the others where they were.
# And no slice pays for the fix.
#
# ## 5 · The fix report (4')

# %%
report = (f"Target: {target} (ROC AUC {before[target]:.3f} before).\n\n"
          f"- Change A, distance filled from the district: {after_a[target]:.3f} at {target} "
          f"({after_a[target] - before[target]:+.3f}). Dropped: no measurable effect.\n"
          f"- Change B, slot hour added: {after_b[target]:.3f} at {target} ({after_b[target] - before[target]:+.3f}); "
          f"overall {summary.roc_auc.iloc[0]:.3f} to {summary.roc_auc.iloc[2]:.3f}; largest fall in any other slice "
          f"{worst_drop:+.3f}. Kept.\n"
          f"- Saving when the desk calls the top quarter: SAR {summary.saving_top_quarter.iloc[0]:,.0f} to "
          f"SAR {summary.saving_top_quarter.iloc[2]:,.0f} per 1,000 appointments.\n"
          f"- Measured once, on months 17 to 20. The comparison with an interval is Day 4's work.\n")
print(report)
U.save("D3_4_fix_report.md", "# Lab 3.4: one change, every slice (ROC AUC, months 17 to 20)\n\n" + report + "\n"
       + U.md(every) + "\n\n" + U.md(summary) + "\n")

# %% [markdown]
# ## ✱ Stretch · Recent months weighted more
#
# A data change in place of a feature change: fit the unchanged model with `model__sample_weight` equal to 3
# for the rows of months 13 to 16 and 1 for earlier rows (pass it through `pipe.fit(X, y,
# model__sample_weight=w)`). Which slices move, and does the booking-channel family explain why?

# %% [markdown]
# ## Checkpoint
#
# 1. Change A looked like the obvious fix. Why test it at all? <details><summary>Answer</summary>Because obvious
#    and true are different things. Distance is constant per patient, so the history features had already
#    absorbed most of what it could tell.</details>
# 2. Change B raises the target slice by 0.2 and lowers another by 0.03. Do you ship it?
#    <details><summary>Answer</summary>Not before you know whether the 0.03 is noise (put an interval on it)
#    and who is in that slice. A fix that moves harm from one group to another is a decision for the owner, not
#    the engineer.</details>
# 3. You tried two changes and kept the better one. What is the risk?
#    <details><summary>Answer</summary>You chose on the validation months, so the chosen change's score is
#    slightly flattering. With two candidates the bias is small; with fifty it is not. Day 4 deals with
#    it.</details>
#
# **Carry forward.** `artifacts/D3_4_fix_report.md`. From Day 4 on, both models read the slot hour.
