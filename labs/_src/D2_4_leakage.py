# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 2.4 · Three planted leaks
#
# Day 2 · Session 4 (Hunting leakage) · 25 min.
#
# The operations analyst's first notebook reports a model that is almost never wrong. You received its feature table
# and its validation. Three things let the answer reach the model. You find each one with a different move
# (time stamps, feature importance, an overlap check), remove it, and write down the score before and after.
#
# **AI policy: AI-tutor.** An assistant may explain a call. Finding the leaks is yours.
#
# **Reference state.** `U.received_table()`: the table and the feature list exactly as the notebook used them.
#
# **Tasks**
# - [ ] 1 · Run the received pipeline; write down its score (3')
# - [ ] 2 · Time stamps: the column recorded after the visit (5')
# - [ ] 3 · Importance: the aggregate that reads the future (7')
# - [ ] 4 · Overlap: patients on both sides of the split (6')
# - [ ] 5 · The leakage audit note (4')
# - [ ] ✱ Stretch · A shuffled-target run as a sanity check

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

received, features = U.received_table()
dictionary = U.columns()
random_folds = list(KFold(5, shuffle=True, random_state=U.SEED).split(received))
print("features of the received pipeline:", features)


def score(table: pd.DataFrame, features: list[str], folds) -> float:
    """ROC AUC of the notebook's boosted model on these features under these folds (all validation rows)."""
    model = U.boosted(num_leaves=63, min_child_samples=10)
    pred = U.oof(U.make_pipeline(model, numeric=features, scale=False), table, folds)
    return float(roc_auc_score(pred.y, pred.p))


audit = []

# %% [markdown]
# ## 1 · The received score (3')

# %%
s0 = score(received, features, random_folds)
print(f"as received: ROC AUC {s0:.3f} under random five-fold")
U.check(s0 > 0.95, "the received pipeline scores above 0.95: too good for a problem this hard")

# %% [markdown]
# Yesterday's honest models were nowhere near this. A score that good is a finding to explain, not a result to
# report.
#
# ## 2 · Time stamps: the column recorded after the visit (5')
#
# ✏️ **Exercise** · Write `recorded_after(features, dictionary)`: the features that the data dictionary says
# are recorded after the appointment.

# %%
def recorded_after(features: list[str], dictionary: pd.DataFrame) -> list[str]:
    # BEGIN SOLUTION
    late = set(dictionary.loc[dictionary.recorded == "after the appointment", "column"])
    return [f for f in features if f in late]
    # END SOLUTION


# %%
try:
    late_cols = recorded_after(features, dictionary)
except NotImplementedError:
    late_cols = U.reference("d2_4_late")
U.keep("d2_4_late", late_cols)
features1 = [f for f in features if f not in late_cols]
s1 = score(received, features1, random_folds)
audit.append({"leak": "a column recorded after the visit: " + ", ".join(late_cols),
              "found with": "time stamps in the data dictionary", "score before": s0, "score after": s1})
print(f"recorded after the appointment: {late_cols}")
print(f"without it: ROC AUC {s1:.3f} (was {s0:.3f})")
U.check(late_cols == ["billed_sar"], "billed_sar is recorded after the visit")

# %% [markdown]
# 🔍 **Look at** the score after removal. It fell, and it is still far above anything honest. One leak can hide
# another.
#
# ## 3 · Importance: the aggregate that reads the future (7')
#
# Fit the model once and ask which features it leans on.

# %%
fitted = U.make_pipeline(U.boosted(), numeric=features1, scale=False).fit(U.frame(received), received.no_show)
names = [n.split("__", 1)[1] for n in fitted[:-1].get_feature_names_out()]
gain = pd.Series(fitted.named_steps["model"].booster_.feature_importance(importance_type="gain"), index=names)
gain = (gain / gain.sum()).sort_values(ascending=False)
U.keep("d2_4_gain", gain.head(5).round(3))
print("share of gain:"); print(gain.head(5).round(3).to_string())

# %% [markdown]
# One feature carries most of the gain. How was it computed? The notebook says:
# `t.groupby("patient_id").no_show.transform("mean")`, on the whole export. You know this line from Lab 1.4: the
# rate contains the outcome of the row itself and of every later appointment.
#
# ✏️ **Exercise** · Prove it. Write `own_outcome_share(table)`: among patients with exactly one appointment in
# the whole export, the share of rows where `patient_no_show_rate` equals the row's own `no_show`. (For such a
# patient an honest history feature knows nothing about the outcome.)

# %%
def own_outcome_share(table: pd.DataFrame) -> float:
    # BEGIN SOLUTION
    visits = U.appointments().patient_id.value_counts()
    once = table[table.patient_id.map(visits) == 1]
    return float((once.patient_no_show_rate == once.no_show).mean())
    # END SOLUTION


# %%
try:
    copied = own_outcome_share(received)
except NotImplementedError:
    copied = U.reference("d2_4_copied")
U.keep("d2_4_copied", copied)
print(f"patients seen once: the feature equals the row's own outcome in {copied:.0%} of rows")
features2 = [f for f in features1 if f != "patient_no_show_rate"]
s2 = score(received, features2, random_folds)
audit.append({"leak": "a future aggregate: patient_no_show_rate over all of the patient's rows",
              "found with": "feature importance, then reading how the feature was built", "score before": s1, "score after": s2})
print(f"without it: ROC AUC {s2:.3f} (was {s1:.3f})")
U.check(copied > 0.99 and s1 - s2 > 0.1, "the aggregate copies the answer; removing it costs more than 0.1 of ROC AUC")

# %% [markdown]
# ## 4 · Overlap: patients on both sides of the split (6')
#
# The notebook validates with random folds, and one of its features is `patient_code`, the patient identifier
# as a number.
#
# ✏️ **Exercise** · Write `patient_overlap(table, folds)`: the share of validation rows whose patient also has
# rows in the training part, averaged over the folds.

# %%
def patient_overlap(table: pd.DataFrame, folds) -> float:
    # BEGIN SOLUTION
    ids = table.patient_id.to_numpy()
    return float(np.mean([np.isin(ids[va], ids[tr]).mean() for tr, va in folds]))
    # END SOLUTION


# %%
try:
    shared = patient_overlap(received, random_folds)
except NotImplementedError:
    shared = U.reference("d2_4_overlap")
U.keep("d2_4_overlap", shared)
print(f"validation rows whose patient is also in training: {shared:.0%}")
grouped_folds = list(GroupKFold(5).split(received, groups=received.patient_id))
features3 = [f for f in features2 if f != "patient_code"]
s3 = score(received, features3, grouped_folds)
audit.append({"leak": "repeated patients across the random splits (and patient_code as a feature)",
              "found with": "an overlap check on patient_id", "score before": s2, "score after": s3})
print(f"patients kept on one side, patient_code dropped: ROC AUC {s3:.3f} (was {s2:.3f})")
U.check(shared > 0.8 and s2 - s3 > 0.015, "almost every validation patient was also a training patient, and that inflated the score")

# %% [markdown]
# 🔍 **Look at** what the random folds were measuring: how well the model recognises patients it has already
# met, including from their *later* appointments. That is contamination between training and validation rows.
# Kept apart, the same model scores lower. This last number is the honest score of the notebook's features.
#
# ## 5 · The leakage audit note (4')
#
# Removing leaks is half of the job. The other half is to give the model, honestly, what the leaks gave it
# dishonestly: the patient's past, from earlier rows only, validated in time order.

# %%
note = pd.DataFrame(audit)
note.index = [f"leak {i}" for i in range(1, len(note) + 1)]
U.keep("d2_4_audit", note)
print(note.round(3).to_string())
honest_table = U.dev_test(U.modelling_table())[0]
pred = U.oof(U.make_pipeline(U.boosted(), scale=False), honest_table, U.time_folds(honest_table))
honest = U.keep("d2_4_honest", float(roc_auc_score(pred.y, pred.p)))
print(f"rebuilt honestly (history from the past only, time-ordered folds): ROC AUC {honest:.3f}")
U.check(s3 < honest < s1, "the honest rebuild beats the cleaned notebook and stays far below the leaking one")
U.save("D2_4_leakage_audit.md", "# Leakage audit of the received no-show pipeline\n\n"
       f"Received score: ROC AUC {s0:.3f} under random five-fold. After removing three leaks: {s3:.3f}.\n"
       f"Rebuilt with history features from the past only, under time-ordered folds: {honest:.3f}.\n\n"
       + U.md(note) + "\n\nThe test months (21 to 24) were not opened.\n")

# %% [markdown]
# ## ✱ Stretch · A shuffled-target run
#
# Shuffle `no_show` within the received table (`received.no_show.sample(frac=1, random_state=1).to_numpy()`),
# rebuild `patient_no_show_rate` from the shuffled column the way the notebook did, and score the received
# pipeline without `billed_sar`. A pipeline without leaks scores 0.5 on a shuffled target. What does this one
# score?

# %% [markdown]
# ## Checkpoint
#
# 1. After removing `billed_sar` the score was still about 0.9. What does that teach?
#    <details><summary>Answer</summary>A leak can hide behind a bigger one. Keep auditing until the score is in
#    the range that honest baselines make plausible.</details>
# 2. Why did feature importance find the second leak and not the third?
#    <details><summary>Answer</summary>Importance shows which feature the model leans on; a feature that
#    carries most of the gain deserves a look at how it was built. The third leak is in the split, which no
#    importance table shows.</details>
# 3. The received score was 0.998, the audited one near 0.6. Did the audit make the model worse?
#    <details><summary>Answer</summary>No. The leaked columns do not exist the evening before, so the 0.998
#    model would have failed on its first day. The audit replaced a number that was never true with one that
#    is.</details>
#
# **Carry forward.** `artifacts/D2_4_leakage_audit.md` is the evidence for the leakage outcome; the capstone
# asks for the same note on your own dataset.
