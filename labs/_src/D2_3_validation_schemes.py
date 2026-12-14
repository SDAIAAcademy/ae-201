# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 2.3 · One model, three schemes
#
# Day 2 · Session 3 (The validation scheme decides the score) · 25 min.
#
# It is month 16. You have one model and three ways to estimate how good it is: random folds, folds that keep
# each patient on one side, and folds in time order. You get three different numbers from the same model and
# the same rows. Then months 17 to 20 arrive and you see which question each number was answering. Last, you
# choose the scheme for five described tasks.
#
# **AI policy: AI-off for your first attempt.** Choosing the split is the core step of the day.
#
# **Reference state.** `U.modelling_table(history=False)` and `data/validation_tasks.json`.
#
# **Tasks**
# - [ ] 1 · Random five-fold on months 1 to 16 (5')
# - [ ] 2 · Patient-grouped five-fold, and the overlap check (5')
# - [ ] 3 · Time-ordered folds, read fold by fold (5')
# - [ ] 4 · What happened next: months 17 to 20 (4')
# - [ ] 5 · Five tasks: the scheme and the reason (6')
# - [ ] ✱ Stretch · A gap of one month between training and validation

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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

table = U.modelling_table(history=False)
dev, test = U.dev_test(table)
early, late = U.last_block(dev)        # months 1 to 16 are "now"; months 17 to 20 are what happens next
print(f"months 1 to 16: {len(early):,} rows, {early.patient_id.nunique():,} patients; months 17 to 20: {len(late):,} rows")


def model():
    """One flexible boosted model on the booking columns (no history features), the same in every scheme."""
    return U.make_pipeline(U.boosted(num_leaves=63, min_child_samples=10), numeric=U.NUMERIC, scale=False)


def auc(folds) -> tuple[float, list[float]]:
    """ROC AUC of the model under a list of folds: all validation rows together, and fold by fold."""
    pred = U.oof(model(), early, folds)
    return float(roc_auc_score(pred.y, pred.p)), [round(float(s), 3) for s in U.fold_scores(pred, roc_auc_score)]


# %% [markdown]
# The score here is **ROC AUC**: its floor is 0.5 whatever the base rate, so numbers from different rows can
# be set side by side.
#
# ## 1 · Random five-fold (5')
#
# ✏️ **Exercise** · Write `random_folds(df)`: five folds from `KFold(5, shuffle=True, random_state=U.SEED)`,
# as a list of `(training positions, validation positions)`.

# %%
def random_folds(df: pd.DataFrame) -> list:
    # BEGIN SOLUTION
    return list(KFold(5, shuffle=True, random_state=U.SEED).split(df))
    # END SOLUTION


# %%
try:
    f_random = random_folds(early)
except NotImplementedError:
    f_random = list(KFold(5, shuffle=True, random_state=U.SEED).split(early))
a_random, by_random = auc(f_random)
print(f"random folds:        ROC AUC {a_random:.3f}   per fold {by_random}")

# %% [markdown]
# ## 2 · Patient-grouped five-fold, and the overlap check (5')
#
# ✏️ **Exercise** · Write `grouped_folds(df)`: five folds from `GroupKFold(5)` with `groups=df.patient_id`,
# so that no patient is on both sides. Then write `overlap(df, folds)`: the share of validation rows whose
# patient also has rows in the training part, averaged over the folds.

# %%
def grouped_folds(df: pd.DataFrame) -> list:
    # BEGIN SOLUTION
    return list(GroupKFold(5).split(df, groups=df.patient_id))
    # END SOLUTION


def overlap(df: pd.DataFrame, folds) -> float:
    # BEGIN SOLUTION
    ids = df.patient_id.to_numpy()
    return float(np.mean([np.isin(ids[va], ids[tr]).mean() for tr, va in folds]))
    # END SOLUTION


# %%
def reference_overlap(df, folds):
    ids = df.patient_id.to_numpy()
    return float(np.mean([np.isin(ids[va], ids[tr]).mean() for tr, va in folds]))


try:
    f_grouped = grouped_folds(early)
except NotImplementedError:
    f_grouped = list(GroupKFold(5).split(early, groups=early.patient_id))
try:
    o_random, o_grouped = overlap(early, f_random), overlap(early, f_grouped)
except NotImplementedError:
    o_random, o_grouped = reference_overlap(early, f_random), reference_overlap(early, f_grouped)
a_grouped, by_grouped = auc(f_grouped)
print(f"patient-grouped:     ROC AUC {a_grouped:.3f}   per fold {by_grouped}")
print(f"validation rows whose patient is also in training: random {o_random:.0%}, grouped {o_grouped:.0%}")
U.check(o_grouped == 0 and o_random > 0.8, "grouped folds share no patient; random folds share almost all")
U.check(a_random - a_grouped > 0.015, "the same model scores lower when it has never seen the patient")

# %% [markdown]
# 🔍 **Look at** the gap. No feature names the patient, yet age, district, distance and insurer together almost
# do. With random folds the model has met nearly every validation patient before and recognises them.
#
# ## 3 · Time-ordered folds, fold by fold (5')
#
# Four folds inside months 1 to 16: each validates on two months and trains on every month before them.

# %%
f_time = U.time_folds(early, n=4)
a_time, by_time = auc(f_time)
o_time = reference_overlap(early, f_time)
blocks = [f"{early.month.iloc[va].min()}-{early.month.iloc[va].max()}" for _, va in f_time]
print(f"time-ordered:        ROC AUC {a_time:.3f}   per fold {dict(zip(blocks, by_time))}")
print(f"validation rows whose patient is also in training: {o_time:.0%}")
app = early[early.booking_channel == "app"]
lead = pd.cut(app.lead_days, [0, 7, 14, 61], labels=["1-7 days ahead", "8-14", "15 or more"])
block = pd.cut(app.month, [0, 8, 10, 12, 14, 16], labels=["1-8", "9-10", "11-12", "13-14", "15-16"])
drift = (app.groupby([lead, block], observed=True).no_show.mean().unstack() * 100).round(1)
U.keep("d2_3_drift", drift)
print("app bookings: no-show rate, %, by lead time (rows) and months (columns):")
print(drift)
U.check(by_time[-1] < by_time[0], "the latest fold scores below the earliest")

# %% [markdown]
# 🔍 **Look at** the last column of the table, then at the last time-ordered fold. Until month 14 an app
# booking made far ahead was the riskiest kind and one made a few days ahead was safe. In months 15 and 16 that
# pattern is gone: the app changed. A model trained on earlier months still believes the old pattern. Random
# folds mix the months, so they cannot show this.
#
# ## 4 · What happened next (4')
#
# Months 17 to 20 arrive. Train on months 1 to 16, score on the new months, and split the new rows into
# patients the model has seen and patients it has not.

# %%
p = U.fit_predict(model(), early, late)
y = late.no_show.to_numpy()
new = ~late.patient_id.isin(early.patient_id).to_numpy()
table3 = pd.DataFrame([
    {"estimate": "random folds, months 1-16", "roc_auc": a_random},
    {"estimate": "patient-grouped folds, months 1-16", "roc_auc": a_grouped},
    {"estimate": "time-ordered folds, months 1-16", "roc_auc": a_time},
    {"estimate": "  the latest of them (months 15-16)", "roc_auc": by_time[-1]},
    {"estimate": "what happened: months 17-20, all rows", "roc_auc": roc_auc_score(y, p)},
    {"estimate": "  returning patients", "roc_auc": roc_auc_score(y[~new], p[~new])},
    {"estimate": "  new patients", "roc_auc": roc_auc_score(y[new], p[new])},
]).set_index("estimate")
U.keep("d2_3_schemes", table3)
U.keep("d2_3_facts", {"overlap_random": o_random, "overlap_time": o_time, "share_new": float(new.mean()),
                      "by_time": dict(zip(blocks, by_time))})
print(table3.round(3))
print(f"new patients in months 17 to 20: {new.mean():.0%} of rows")
U.check(table3.roc_auc["  new patients"] < table3.roc_auc["  returning patients"], "new patients are harder than returning ones")

# %% [markdown]
# 🔍 **Look at** which estimate matches which line. Random folds predicted the score for **returning** patients.
# Grouped folds were closer to the score for **new** patients. Time-ordered folds showed, fold by fold, that the
# score is **not stable in time**. Three schemes, three questions. For the no-show model, which scores tomorrow's
# appointments of mostly known patients, the question is the time-ordered one, with new patients reported
# separately.
#
# ## 5 · Five tasks: the scheme and the reason (6')
#
# ✏️ **Exercise** · Read the five tasks. For each, return the scheme (`"random"`, `"grouped"` or
# `"time-ordered"`) and a one-line reason.

# %%
tasks = U.js("validation_tasks")
for t in tasks:
    print(t["id"], "·", t["task"])


def my_schemes() -> dict:
    # BEGIN SOLUTION
    return {
        "T1": ("time-ordered", "used on the future: train on the past, validate on later months"),
        "T2": ("grouped", "every scored patient is new: keep each patient on one side"),
        "T3": ("random", "one row per patient, one month, the same process for labelled and unlabelled rows"),
        "T4": ("grouped", "new doctors at use: no doctor on both sides"),
        "T5": ("time-ordered", "a forecast: random folds would train on weeks after the ones scored"),
    }
    # END SOLUTION


# %%
key = U.js("reference/validation_tasks_key")
try:
    mine = my_schemes()
except NotImplementedError:
    print("↪ using the reference answers")
    mine = {k: (v["scheme"], v["reason"]) for k, v in key.items()}
right = sum(mine[k][0] == key[k]["scheme"] for k in key)
sheet = pd.DataFrame([{"task": k, "scheme": mine[k][0], "reason": mine[k][1],
                       "matches the reference": "yes" if mine[k][0] == key[k]["scheme"] else "no"} for k in key]).set_index("task")
print(sheet.to_string())
U.check(right >= 4, f"{right} of 5 schemes match the reference (4 are needed)")
U.save("D2_3_schemes.md", "# Lab 2.3: one model, three validation schemes (ROC AUC)\n\n" + U.md(table3)
       + "\n\n## Five tasks\n\n" + sheet.to_markdown() + "\n")

# %% [markdown]
# ## ✱ Stretch · A gap between training and validation
#
# In production the model is retrained monthly, so on the last day of a month it is a month old. Build
# time-ordered folds that leave one month unused between the training block and the validation block, and
# compare the score with task 3.

# %% [markdown]
# ## Checkpoint
#
# 1. Random folds gave the highest number. Was it wrong? <details><summary>Answer</summary>It was a right answer
#    to a narrow question: how well does the model do on appointments of patients it already knows, in months
#    mixed with its training months? That is not how the model will be used.</details>
# 2. When is the grouped estimate the one to report? <details><summary>Answer</summary>When the model will meet
#    units it has never seen: a new clinic's patients, new doctors, new customers.</details>
# 3. The four time-ordered folds average 0.65, and the latest is clearly lower. Which number goes to the
#    director? <details><summary>Answer</summary>Both, with the reason: the booking app changed, the model had
#    learnt the old behaviour, and the latest fold is the best guide to next month.</details>
#
# **Carry forward.** From now on every score is on `U.time_folds`. `artifacts/D2_3_schemes.md` is the evidence
# for the first course outcome.
