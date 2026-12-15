# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 3.4 · Labels you can trust
#
# Day 3 · Session 4 (Labels you can trust) · 25 min.
#
# Every score of the last three days compared predictions with the `no_show` column, as if it were the truth.
# It is a record made by twelve front desks. Two coders labelled 600 appointments of months 17 to 20 again from
# the desk register and the call log, first with the old one-line guideline ("did not attend"), then with a
# written one. You measure how far they agree, find which events they disagree on, and estimate what the label
# noise does to every score you have reported.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.label_audit()`: the audit sample, with `p_boosted` from the supplied predictions. No
# model is trained here.
#
# **Tasks**
# - [ ] 1 · The events behind the labels (4')
# - [ ] 2 · Agreement and Cohen's kappa by hand (6')
# - [ ] 3 · Where the coders part; the written guideline (4')
# - [ ] 4 · The noise ceiling: what a perfect model would score (6')
# - [ ] 5 · The label note: guideline, relabelling, re-check (5')
# - [ ] ✱ Stretch · How many audit rows would a kappa of 0.8 need?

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
from sklearn.metrics import precision_score, recall_score, roc_auc_score

audit = U.label_audit()
print(f"{len(audit)} appointments, {audit.clinic.nunique()} clinics, months {audit.month.min()} to {audit.month.max()}")

# %% [markdown]
# ## 1 · The events behind the labels (4')
#
# The written guideline defines a no-show as **a slot lost without two hours' notice**: no contact, a
# cancellation less than two hours before the slot, or an arrival too late to be seen. `adjudicated` applies it
# to each event.

# %%
events = pd.crosstab(audit.event, audit.recorded, margins=True)
U.keep("d3_4_events", events)
print("event against the recorded no_show:"); print(events)
lost = audit[(audit.recorded == 0) & (audit.adjudicated == 1)]
print("\nslots lost but recorded as attended, by clinic:", lost.clinic.value_counts().to_dict())

# %% [markdown]
# 🔍 **Look at** the late cancellations: half are recorded as no-shows, half as attended. Two desks code a late
# cancellation as "cancelled", which the export turns into 0. The label means different things in different
# clinics, and no model can see that.
#
# ## 2 · Agreement and Cohen's kappa by hand (6')
#
# Two coders who both say "attended" for 80% of rows agree on many rows by chance alone. **Cohen's kappa**
# removes that: `(observed - chance) / (1 - chance)`, where `chance = pa × pb + (1 - pa) × (1 - pb)` and `pa`,
# `pb` are the shares of rows each coder labels 1.
#
# ✏️ **Exercise** · Write `agreement(a, b)`: return the observed agreement, the chance agreement and kappa.

# %%
def agreement(a, b) -> tuple[float, float, float]:
    # BEGIN SOLUTION
    a, b = np.asarray(a), np.asarray(b)
    observed = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    chance = float(pa * pb + (1 - pa) * (1 - pb))
    return observed, chance, (observed - chance) / (1 - chance)
    # END SOLUTION


# %%
print(pd.crosstab(audit.coder_a_old, audit.coder_b_old, rownames=["coder A"], colnames=["coder B"]))
try:
    old = agreement(audit.coder_a_old, audit.coder_b_old)
except NotImplementedError:
    old = tuple(U.reference("d3_4_old"))
U.keep("d3_4_old", list(old))
print(f"old guideline: observed {old[0]:.3f}, chance {old[1]:.3f}, kappa {old[2]:.3f}")
U.check(abs(old[2] - U.kappa(audit.coder_a_old, audit.coder_b_old)) < 1e-9, "kappa agrees with the reference")

# %% [markdown]
# 92% agreement sounds high. Kappa says that a good part of it is the easy majority: two coders who labelled
# at random with their own rates would already agree on two rows in three.
#
# ## 3 · Where the coders part (4')

# %%
apart = audit.assign(disagree=audit.coder_a_old != audit.coder_b_old)
where = apart.groupby("event").disagree.agg(["size", "sum", "mean"]).rename(columns={"sum": "disagreements", "mean": "share"})
U.keep("d3_4_where", where)
print(where.round(3))
new = (float((audit.coder_a_new == audit.coder_b_new).mean()), U.kappa(audit.coder_a_new, audit.coder_b_new))
U.keep("d3_4_new", list(new))
print(f"written guideline: observed {new[0]:.3f}, kappa {new[1]:.3f}")
U.check(new[1] > old[2] + 0.15, "the written guideline raises kappa well above the old one")

# %% [markdown]
# 🔍 **Look at** the share column. The coders rarely disagree on a plain attendance or a plain no-contact; they
# disagree on late cancellations and late arrivals, the cases the one-line guideline never decided. The fix is a
# rule for each such case, not a third coder.
#
# ## 4 · The noise ceiling (6')
#
# Suppose a model predicted the adjudicated label perfectly. It would still be scored against `recorded`.
#
# ✏️ **Exercise** · Write `ceiling(recorded, truth)`: the precision and recall that a perfect predictor of
# `truth` would show when measured against `recorded` (use `precision_score` and `recall_score`).

# %%
def ceiling(recorded, truth) -> tuple[float, float]:
    # BEGIN SOLUTION
    return float(precision_score(recorded, truth)), float(recall_score(recorded, truth))
    # END SOLUTION


# %%
try:
    top = ceiling(audit.recorded, audit.adjudicated)
except NotImplementedError:
    top = tuple(U.reference("d3_4_ceiling"))
U.keep("d3_4_ceiling", list(top))
print(f"a perfect model, scored against the recorded labels: precision {top[0]:.3f}, recall {top[1]:.3f}")
desks = lost.clinic.value_counts()[lambda n: n >= 5].index        # the desks where it happens often
two = audit.clinic.isin(desks)
rank = pd.DataFrame({"rows": [int(two.sum()), int((~two).sum())],
                     "ROC AUC, recorded": [roc_auc_score(audit.recorded[m], audit.p_boosted[m]) for m in (two, ~two)],
                     "ROC AUC, adjudicated": [roc_auc_score(audit.adjudicated[m], audit.p_boosted[m]) for m in (two, ~two)]},
                    index=["the two desks", "the other ten"])
U.keep("d3_4_rank", rank)
print(rank.round(3))
U.check(top[0] < 0.95, "label noise caps the precision a model of the true events can show on these labels")

# %% [markdown]
# 🔍 **Look at** both results. No model of what really happened can show a precision above the ceiling on
# these labels, however good it is; a model that does has learnt the recording errors, so a release gate set
# above the ceiling can never be passed honestly. And at the two desks the model was trained to
# treat late cancellers as attenders: its ranking there is worse against the true events than the recorded
# ones say.
#
# ## 5 · The label note (5')
#
# ✏️ **Exercise** · Fill `label_note()`: the written rule for the two ambiguous events, which rows to relabel
# and from what source, and how you will check the relabelled data before retraining.

# %%
def label_note() -> dict:
    # BEGIN SOLUTION
    return {
        "rule": "A no-show is a slot lost without two hours' notice: no contact, a cancellation less than two hours "
                "before the slot, or an arrival too late to be seen and rebooked. A cancellation two hours or more "
                "before the slot is not a no-show and the row leaves the population.",
        "relabel": "Every training and validation row of the two desks that code late cancellations as cancelled, "
                   "relabelled from the desk register's cancellation time; no other clinic is changed.",
        "check": "Two coders label a fresh sample of 50 rows per clinic with the written rule; kappa must stay at or "
                 "above 0.9, then the model is retrained and every slice score is reported again.",
    }
    # END SOLUTION


# %%
try:
    note = label_note()
except NotImplementedError:
    note = U.reference("d3_4_note")
U.keep("d3_4_note", note)
text = ("# Lab 3.4: the label note\n\n"
        f"- Old guideline: agreement {old[0]:.1%}, kappa {old[2]:.2f}. Written guideline: agreement {new[0]:.1%}, kappa {new[1]:.2f}.\n"
        f"- Noise ceiling on the recorded labels: precision {top[0]:.2f} for a perfect model.\n"
        f"- Rule: {note['rule']}\n- Relabel: {note['relabel']}\n- Check: {note['check']}\n")
U.save("D3_4_label_note.md", text)
print(text)
U.check(all(len(v) > 40 for v in note.values()), "the note states a rule, a relabelling and a check")

# %% [markdown]
# ## ✱ Stretch · How large an audit?
#
# Resample the 600 rows with replacement 500 times and compute the kappa of the old guideline each time. How
# wide is the 95% interval? Repeat with 200 rows drawn from the 600. How many rows would you need before you
# could tell a kappa of 0.74 from one of 0.80?

# %% [markdown]
# ## Checkpoint
#
# 1. Two coders agree on 95% of rows, and both label 5% of rows as no-shows. Is the guideline good?
#    <details><summary>Answer</summary>Not shown. Chance agreement is 0.05 × 0.05 + 0.95 × 0.95 = 0.905, so
#    kappa is (0.95 - 0.905) / 0.095 = 0.47: moderate at best.</details>
# 2. A release gate demands precision 0.90 on the recorded labels. The noise ceiling is 0.87. What do you tell
#    the owner? <details><summary>Answer</summary>That no model can pass that gate honestly on these labels. Fix
#    the labels, or set the gate against adjudicated labels on an audit sample.</details>
# 3. Why not simply drop the two desks' rows? <details><summary>Answer</summary>Their patients would then be
#    outside the data the model learns from, and the model would still be used on them. Relabel from the
#    register instead, and keep them.</details>
#
# **Carry forward.** `artifacts/D3_4_label_note.md`. The model card of Lab 4.4 cites it.
