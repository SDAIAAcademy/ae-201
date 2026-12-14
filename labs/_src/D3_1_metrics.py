# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 3.1 · Three thresholds and a curve
#
# Day 3 · Session 1 (Metrics that match the decision) · 25 min.
#
# A model gives a probability; the desk needs a list. You turn probabilities into decisions at three
# thresholds, compute precision, recall and F1 from the four counts, then step back to the whole
# precision-recall curve and its area, for two models on the same validation rows.
#
# **AI policy: AI-off for your first attempt.** The metric is the core step of the day: compute it by hand first.
#
# **Reference state.** `U.supplied_predictions()`: months 17 to 20, with the probabilities of the logistic model
# (`p_linear`) and of the boosted model (`p_boosted`), both trained on months 1 to 16. No model is trained here.
#
# **Tasks**
# - [ ] 1 · The confusion matrix at 0.5, from four counts (5')
# - [ ] 2 · Precision, recall and F1 at three thresholds (7')
# - [ ] 3 · The precision-recall curve and its area (6')
# - [ ] 4 · Two models on the same curve (4')
# - [ ] 5 · What the desk's capacity picks on the curve (3')
# - [ ] ✱ Stretch · Precision in the daily top twenty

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
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

pred = U.supplied_predictions()
y = pred.no_show.to_numpy()
p = pred.p_boosted.to_numpy()
print(f"{len(pred):,} appointments of months 17 to 20; no-show rate {y.mean():.1%}")

# %% [markdown]
# ## 1 · The confusion matrix at 0.5 (5')
#
# "Flagged" means: the model's probability is at or above the threshold, so the patient gets a call.
#
# ✏️ **Exercise** · Write `counts(y, p, threshold)`: a dictionary with `TP` (flagged, did not come), `FP`
# (flagged, came), `FN` (not flagged, did not come) and `TN` (not flagged, came). Use comparisons and sums.

# %%
def counts(y, p, threshold: float) -> dict:
    # BEGIN SOLUTION
    flagged = p >= threshold
    return {"TP": int((flagged & (y == 1)).sum()), "FP": int((flagged & (y == 0)).sum()),
            "FN": int((~flagged & (y == 1)).sum()), "TN": int((~flagged & (y == 0)).sum())}
    # END SOLUTION


# %%
try:
    c50 = counts(y, p, 0.5)
except NotImplementedError:
    c50 = U.reference("d3_1_counts")
U.keep("d3_1_counts", c50)
print("threshold 0.5:", c50)
U.check(c50 == U.confusion(y, p >= 0.5) and sum(c50.values()) == len(y), "the four counts are right and add up to every row")

# %% [markdown]
# 🔍 **Look at** how few patients are flagged at 0.5. The default threshold of every library is a habit, not a
# decision.
#
# ## 2 · Precision, recall and F1 at three thresholds (7')
#
# ✏️ **Exercise** · Write `prf(c)`: from a dictionary of the four counts, return precision (of the flagged, the
# share who did not come), recall (of those who did not come, the share flagged) and F1 (their harmonic mean:
# `2 × precision × recall / (precision + recall)`).

# %%
def prf(c: dict) -> tuple[float, float, float]:
    # BEGIN SOLUTION
    precision = c["TP"] / max(1, c["TP"] + c["FP"])
    recall = c["TP"] / max(1, c["TP"] + c["FN"])
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return precision, recall, f1
    # END SOLUTION


# %%
rows = []
for t in [0.15, 0.30, 0.50]:
    c = U.confusion(y, p >= t)
    try:
        pr, rc, f1 = prf(c)
    except NotImplementedError:
        pr, rc, f1 = U.reference(f"d3_1_prf_{t}")
    U.keep(f"d3_1_prf_{t}", [pr, rc, f1])
    rows.append({"threshold": t, "flagged": c["TP"] + c["FP"], "share flagged": (c["TP"] + c["FP"]) / len(y),
                 "precision": pr, "recall": rc, "F1": f1, **c})
at = pd.DataFrame(rows).set_index("threshold")
U.keep("d3_1_thresholds", at)
print(at.round(3))
U.check(at.recall.is_monotonic_decreasing and at.precision.is_monotonic_increasing,
        "a higher threshold buys precision with recall")

# %% [markdown]
# 🔍 **Look at** F1. It picks a threshold for you by weighing precision and recall equally. The desk does not
# weigh them equally: a missed no-show costs SAR 150, a needless call SAR 12. F1 answers a question nobody asked.
#
# ## 3 · The precision-recall curve and its area (6')
#
# Every threshold is one point. The curve shows them all; **average precision** is the area under it.

# %%
prec, rec, thr = precision_recall_curve(y, p)
ap, auc = float(average_precision_score(y, p)), float(roc_auc_score(y, p))
print(f"boosted model: average precision {ap:.3f} (floor: the base rate, {y.mean():.3f}); ROC AUC {auc:.3f} (floor 0.5)")
plt = U.style()
fig, ax = plt.subplots()
ax.plot(rec, prec, label=f"boosted (AP {ap:.3f})")
ax.axhline(y.mean(), linestyle="--", color="grey", label="base rate")
ax.set_xlabel("recall: share of no-shows flagged"); ax.set_ylabel("precision: share of calls that hit"); ax.legend()

# %% [markdown]
# 🔍 **Look at** the two summary numbers. A ROC AUC above 0.7 sounds comfortable. The same model's precision is
# under 50% over most of the curve. With a rare outcome, ROC AUC is flattered by the many easy "comes" rows;
# the precision-recall curve shows what the desk will live with.
#
# ## 4 · Two models on the same curve (4')
#
# ✏️ **Exercise** · Write `two_models(pred)`: a dictionary with the average precision of `p_linear` and of
# `p_boosted` on the same rows.

# %%
def two_models(pred: pd.DataFrame) -> dict:
    # BEGIN SOLUTION
    return {m: float(average_precision_score(pred.no_show, pred[m])) for m in ["p_linear", "p_boosted"]}
    # END SOLUTION


# %%
try:
    both = two_models(pred)
except NotImplementedError:
    both = U.reference("d3_1_two")
U.keep("d3_1_two", both)
print({k: round(v, 3) for k, v in both.items()})
pl, rl, _ = precision_recall_curve(y, pred.p_linear)
ax.plot(rl, pl, label=f"logistic (AP {both['p_linear']:.3f})"); ax.legend()
U.savefig(fig, "D3_1_precision_recall.png")
U.check(abs(both["p_boosted"] - ap) < 1e-9, "the boosted model's average precision matches task 3")

# %% [markdown]
# ## 5 · What the desk's capacity picks (3')
#
# The desk can call about a quarter of tomorrow's patients. That is one point on the curve.
#
# ✏️ **Exercise** · Write `at_capacity(y, p, share)`: flag the `share` of rows with the highest probabilities
# (`U.top_share(p, share)`) and return the lowest flagged probability, the precision and the recall.

# %%
def at_capacity(y, p, share: float) -> tuple[float, float, float]:
    # BEGIN SOLUTION
    flagged = U.top_share(p, share)
    pr, rc, _ = prf(U.confusion(y, flagged))
    return float(p[flagged].min()), pr, rc
    # END SOLUTION


# %%
try:
    cap = at_capacity(y, p, 0.25)
except NotImplementedError:
    cap = tuple(U.reference("d3_1_capacity"))
U.keep("d3_1_capacity", list(cap))
print(f"calling the top quarter: every probability from {cap[0]:.3f} up; precision {cap[1]:.1%}, recall {cap[2]:.1%}")
print(f"saving against calling nobody: SAR {U.saving(y, U.top_share(p, 0.25)):,.0f} per 1,000 appointments")
U.check(cap[1] > U.break_even(), "at the desk's capacity the calls hit often enough to pay")
U.save("D3_1_metrics.md", "# Lab 3.1: the boosted model on months 17 to 20\n\n" + U.md(at) +
       f"\n\nAverage precision {ap:.3f} (logistic {both['p_linear']:.3f}); ROC AUC {auc:.3f}.\n"
       f"Top quarter: threshold {cap[0]:.3f}, precision {cap[1]:.1%}, recall {cap[2]:.1%}.\n")

# %% [markdown]
# ## ✱ Stretch · Precision in the daily top twenty
#
# The desk works day by day. For each day of months 17 to 20, take the twenty highest probabilities across all
# clinics and compute the share that did not come. Plot it by day. How much does a "good" model's daily hit
# rate move?

# %% [markdown]
# ## Checkpoint
#
# 1. Precision 45%, recall 12% at threshold 0.5. In words? <details><summary>Answer</summary>Of the patients
#    flagged, 45% would not have come; of all patients who did not come, the list contained 12%.</details>
# 2. Why is F1 a poor guide for the desk? <details><summary>Answer</summary>It weighs a missed no-show and a
#    needless call equally. The desk's cost table says one costs twelve times the other, and a call only works
#    three times in ten.</details>
# 3. Model A has ROC AUC 0.74 and model B 0.73. Is A better for the desk?
#    <details><summary>Answer</summary>Not known from that. The desk uses the top quarter of the list; compare
#    precision and recall there, or average precision, on the same rows, with an interval (Day 4).</details>
#
# **Carry forward.** `artifacts/D3_1_precision_recall.png` and `D3_1_metrics.md`. Lab 3.2 loads the supplied
# predictions again.
