# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 3.2 · Calibrate and choose a threshold
#
# Day 3 · Session 2 (Calibration by bands and thresholds) · 25 min.
#
# A threshold taken from costs only works if a predicted 30% means 30%. You check that for two boosted models
# (one of them trained with class weights), calibrate the one that fails on one block of months, verify on the
# next block, and choose the threshold with the lowest expected cost.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.supplied_predictions()`: `p_boosted` and `p_weighted` (the same model trained with
# `class_weight="balanced"`), months 17 to 20. No model is trained here.
#
# **Tasks**
# - [ ] 1 · Calibration table and plot for two models (6')
# - [ ] 2 · Calibrate on one block, check on the next (7')
# - [ ] 3 · Expected saving across thresholds (5')
# - [ ] 4 · Choose the threshold; compare with break-even (4')
# - [ ] 5 · The operating note for the desk (3')
# - [ ] ✱ Stretch · Sigmoid against isotonic calibration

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
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

pred = U.supplied_predictions()
first, second = pred[pred.month <= 18], pred[pred.month >= 19]      # calibrate on 17-18, verify on 19-20
cost = U.cost_table()
print(f"months 17-18: {len(first):,} rows; months 19-20: {len(second):,} rows; break-even probability {U.break_even():.3f}")

# %% [markdown]
# ## 1 · Calibration table and plot for two models (6')
#
# ✏️ **Exercise** · Write `calibration_table(y, p, bins=10)`: cut the rows into `bins` groups of equal size by
# predicted probability (`pd.qcut(p, bins, duplicates="drop")`) and return, per group, the mean predicted
# probability (`predicted`), the observed no-show rate (`observed`) and the number of rows (`n`).

# %%
def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    # BEGIN SOLUTION
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    g = d.groupby(pd.qcut(d.p, bins, duplicates="drop"), observed=True)
    return pd.DataFrame({"predicted": g.p.mean(), "observed": g.y.mean(), "n": g.size()}).reset_index(drop=True)
    # END SOLUTION


# %%
def cal(name, y, p):
    try:
        t = calibration_table(y, p)
    except NotImplementedError:
        t = U.reference(name)
    return U.keep(name, t)


cal_plain = cal("d3_2_cal_plain", pred.no_show, pred.p_boosted)
cal_weighted = cal("d3_2_cal_weighted", pred.no_show, pred.p_weighted)
print("boosted:"); print(cal_plain.round(3).T)
print("boosted with class weights:"); print(cal_weighted.round(3).T)
print(f"mean predicted probability: boosted {pred.p_boosted.mean():.3f}, weighted {pred.p_weighted.mean():.3f}; "
      f"observed rate {pred.no_show.mean():.3f}")
print(f"ROC AUC: boosted {roc_auc_score(pred.no_show, pred.p_boosted):.3f}, weighted {roc_auc_score(pred.no_show, pred.p_weighted):.3f}")
plt = U.style()
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot([0, 0.9], [0, 0.9], linestyle="--", color="grey", label="perfect")
ax.plot(cal_plain.predicted, cal_plain.observed, marker="o", label="boosted")
ax.plot(cal_weighted.predicted, cal_weighted.observed, marker="o", label="with class weights")
ax.set_xlabel("predicted probability"); ax.set_ylabel("observed no-show rate"); ax.legend()
U.check(pred.p_weighted.mean() > 1.5 * pred.no_show.mean(), "class weights inflate the probabilities")

# %% [markdown]
# 🔍 **Look at** three things. The class-weighted model ranks patients about as well (same ROC AUC), and its
# probabilities are far too high: class weights tell the model that no-shows are as common as attendance. The
# plain model sits near the diagonal, a little below it or above it: check which, and remember that it was
# trained on months in which fewer patients missed.
#
# ## 2 · Calibrate on one block, check on the next (7')
#
# **Isotonic regression** learns a rising step function from predicted probability to observed rate. It must
# be fitted on rows the model was not trained on, and checked on other rows again.
#
# ✏️ **Exercise** · Write `calibrate(p_fit, y_fit, p_apply)`: fit `IsotonicRegression(out_of_bounds="clip")` on
# the first two arguments and return the calibrated values of `p_apply`.

# %%
def calibrate(p_fit, y_fit, p_apply) -> np.ndarray:
    # BEGIN SOLUTION
    iso = IsotonicRegression(out_of_bounds="clip").fit(np.asarray(p_fit), np.asarray(y_fit))
    return iso.predict(np.asarray(p_apply))
    # END SOLUTION


# %%
y2 = second.no_show.to_numpy()
try:
    p_cal = calibrate(first.p_weighted, first.no_show, second.p_weighted)
except NotImplementedError:
    print("↪ using the reference calibration")
    p_cal = IsotonicRegression(out_of_bounds="clip").fit(first.p_weighted, first.no_show).predict(second.p_weighted)
brier = pd.Series({"weighted, as trained": brier_score_loss(y2, second.p_weighted),
                   "weighted, calibrated on months 17-18": brier_score_loss(y2, p_cal),
                   "boosted, as trained": brier_score_loss(y2, second.p_boosted),
                   "always the base rate": brier_score_loss(y2, np.full(len(y2), y2.mean()))}, name="Brier score, months 19-20")
U.keep("d3_2_brier", brier)
print(brier.round(4).to_string())
print(f"mean probability after calibration {p_cal.mean():.3f}; observed rate in months 19-20 {y2.mean():.3f}")
cal_after = cal("d3_2_cal_after", y2, p_cal)
ax.plot(cal_after.predicted, cal_after.observed, marker="s", label="weighted, calibrated")
ax.legend(); U.savefig(fig, "D3_2_calibration.png")
U.check(brier.iloc[1] < brier.iloc[0] - 0.02, "calibration repairs the weighted model's probabilities")

# %% [markdown]
# 🔍 **Look at** the Brier scores (mean squared error of the probabilities; lower is better). Calibration does
# not change the order of the patients. It changes what the numbers mean, which is what a cost-based threshold
# needs.
#
# ## 3 · Expected saving across thresholds (5')
#
# ✏️ **Exercise** · Write `saving_curve(y, p, thresholds)`: for each threshold, the share of patients flagged
# (`flagged`) and the saving in SAR per 1,000 appointments against calling nobody (`U.saving(y, p >= t)`).
# Return a DataFrame indexed by threshold.

# %%
def saving_curve(y, p, thresholds) -> pd.DataFrame:
    # BEGIN SOLUTION
    rows = [{"threshold": t, "flagged": float((p >= t).mean()), "saving": U.saving(y, p >= t)} for t in thresholds]
    return pd.DataFrame(rows).set_index("threshold")
    # END SOLUTION


# %%
grid = np.round(np.arange(0.10, 0.61, 0.05), 2)
try:
    curve = saving_curve(y2, p_cal, grid)
except NotImplementedError:
    curve = U.reference("d3_2_curve")
    curve.index = [float(i) for i in curve.index]
    curve.index.name = "threshold"
U.keep("d3_2_curve", curve)
print(curve.round(3))

# %% [markdown]
# ## 4 · Choose the threshold (4')
#
# Theory says: with calibrated probabilities, call when `p × 0.30 × 150 > 12`, so at the break-even probability.
#
# ✏️ **Exercise** · Write `choose(curve)`: the threshold with the largest saving.

# %%
def choose(curve: pd.DataFrame) -> float:
    # BEGIN SOLUTION
    return float(curve.saving.idxmax())
    # END SOLUTION


# %%
try:
    chosen = choose(curve)
except NotImplementedError:
    chosen = U.reference("d3_2_chosen")
U.keep("d3_2_chosen", chosen)
raw_saving = U.saving(y2, second.p_weighted.to_numpy() >= chosen)
facts = U.keep("d3_2_facts", {"chosen": chosen, "saving": float(curve.saving[chosen]), "flagged": float(curve.flagged[chosen]),
                              "same_threshold_uncalibrated": float(raw_saving),
                              "flagged_uncalibrated": float((second.p_weighted >= chosen).mean()),
                              "top_quarter": float(U.saving(y2, U.top_share(p_cal, 0.25)))})
print(f"chosen threshold {chosen:.2f} (break-even {U.break_even():.3f}): saving SAR {facts['saving']:,.0f} per 1,000, "
      f"{facts['flagged']:.0%} of patients called")
print(f"the same threshold on the uncalibrated weighted model: {facts['flagged_uncalibrated']:.0%} called, "
      f"saving SAR {raw_saving:,.0f}")
print(f"calling the top quarter by capacity: saving SAR {facts['top_quarter']:,.0f}")
U.check(abs(chosen - U.break_even()) <= 0.08, "the empirical optimum is near the break-even probability")
U.check(facts["saving"] > raw_saving, "the threshold only works on calibrated probabilities")

# %% [markdown]
# 🔍 **Look at** the second line. The same threshold applied to uncalibrated probabilities calls far too many
# patients and gives the saving away. A threshold belongs to a model *and* its calibration.
#
# ## 5 · The operating note for the desk (3')

# %%
note = (f"Operate the no-show model at probability {chosen:.2f} on calibrated scores (calibrated on the two most "
        f"recent months with outcomes). On months 19 to 20 this calls {facts['flagged']:.0%} of patients and saves SAR "
        f"{facts['saving']:,.0f} per 1,000 appointments against calling nobody. Recalibrate monthly: the no-show "
        f"rate moves. If the desk cannot call that many, call from the top of the list; the saving falls to SAR "
        f"{facts['top_quarter']:,.0f} at a quarter of patients." if facts["flagged"] > 0.25 else
        f"Operate the no-show model at probability {chosen:.2f} on calibrated scores (calibrated on the two most "
        f"recent months with outcomes). On months 19 to 20 this calls {facts['flagged']:.0%} of patients, within the desk's "
        f"capacity, and saves SAR {facts['saving']:,.0f} per 1,000 appointments against calling nobody. "
        f"Recalibrate monthly: the no-show rate moves.")
print(note)
U.save("D3_2_threshold.md", "# Lab 3.2: operating threshold\n\n" + U.md(curve) + "\n\n" + note + "\n\n" + brier.round(4).to_markdown() + "\n")

# %% [markdown]
# ## ✱ Stretch · Sigmoid against isotonic
#
# Isotonic regression is flexible and needs a few thousand rows. The sigmoid method (Platt scaling) fits two
# numbers: a logistic regression of the outcome on the model's log-odds. Calibrate `p_weighted` with it on
# months 17 to 18 and compare the Brier score on months 19 to 20 with the isotonic one.

# %% [markdown]
# ## Checkpoint
#
# 1. Two models have the same ROC AUC; one says 0.52 on average, the base rate is 0.20. What is wrong with the
#    second, and what is not? <details><summary>Answer</summary>Its ranking is fine. Its probabilities are
#    inflated, so any decision that reads them as probabilities (a cost threshold, an expected count) is
#    wrong.</details>
# 2. Why fit the calibration on months 17 to 18 and not on the training months?
#    <details><summary>Answer</summary>A model is over-confident on rows it was trained on. Calibration needs
#    rows the model has not seen, and the most recent ones, because the rate drifts.</details>
# 3. The cost of a call doubles. Which way does the threshold move? <details><summary>Answer</summary>Up: the
#    break-even probability is the call cost divided by (success rate × slot cost), so it doubles too. Fewer
#    patients are worth calling.</details>
#
# **Carry forward.** `artifacts/D3_2_calibration.png` and `D3_2_threshold.md`. Lab 3.3 uses the break-even
# probability as the operating threshold, so it does not depend on this notebook.
