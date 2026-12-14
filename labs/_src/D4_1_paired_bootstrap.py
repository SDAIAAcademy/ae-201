# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 4.1 · A paired bootstrap
#
# Day 4 · Session 1 (Is the challenger better) · 25 min.
#
# The boosted model (the challenger) scores a little above the logistic model (the baseline). Is that a
# difference or noise, and is it large enough to be worth a change in production? You compute the difference on
# the same rows, put a 95% interval on it with a paired bootstrap, and judge it against the minimum effect the
# clinic set. The result is a one-page memo that a reviewer can reproduce.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.fold_predictions()`: out-of-fold probabilities of both models on the five
# time-ordered folds, the same rows for both. No model is trained here.
#
# **Tasks**
# - [ ] 1 · Fold scores of both models and their differences (5')
# - [ ] 2 · Paired bootstrap of the ranking difference (7')
# - [ ] 3 · The same for the saving in SAR (5')
# - [ ] 4 · Against the minimum effect: the verdict (4')
# - [ ] 5 · The one-page comparison memo (4')
# - [ ] ✱ Stretch · Resample patients in place of rows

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

fp = U.fold_predictions()
cost = U.cost_table()
N_BOOT = U.pick(400, 100)
print(f"{len(fp):,} validation rows in {fp.fold.nunique()} folds; minimum effect set by the clinic: "
      f"SAR {cost['minimum_saving_per_1000']} per 1,000 appointments")


def saving_top_quarter(y, p) -> float:
    """SAR saved per 1,000 appointments when the desk calls the quarter with the highest scores."""
    return U.saving(y, U.top_share(p, 0.25))


# %% [markdown]
# ## 1 · Fold scores and their differences (5')
#
# ✏️ **Exercise** · Write `fold_table(fp, metric)`: one row per fold with the metric of `p_baseline`, of
# `p_challenger` and their `difference` (challenger minus baseline). `metric(y, p)` is a function.

# %%
def fold_table(fp: pd.DataFrame, metric) -> pd.DataFrame:
    # BEGIN SOLUTION
    rows = []
    for k, g in fp.groupby("fold"):
        b, c = metric(g.no_show.to_numpy(), g.p_baseline.to_numpy()), metric(g.no_show.to_numpy(), g.p_challenger.to_numpy())
        rows.append({"fold": k, "baseline": b, "challenger": c, "difference": c - b})
    return pd.DataFrame(rows).set_index("fold")
    # END SOLUTION


# %%
def safe_table(name, metric):
    try:
        t = fold_table(fp, metric)
    except NotImplementedError:
        t = U.reference(name)
    return U.keep(name, t)


ap_folds = safe_table("d4_1_ap_folds", average_precision_score)
print(ap_folds.round(4))
print(f"mean difference in average precision: {ap_folds.difference.mean():+.4f}; "
      f"challenger ahead in {(ap_folds.difference > 0).sum()} of {len(ap_folds)} folds")
print(f"spread of each model's score over folds: {ap_folds.baseline.std():.3f}; spread of the difference: {ap_folds.difference.std():.4f}")

# %% [markdown]
# 🔍 **Look at** the last line. Each model's score moves a lot from fold to fold, because the months differ. The
# **difference** moves far less, because both models are scored on the same rows: what makes a month hard is
# hard for both. That is what "paired" buys.
#
# ## 2 · A paired bootstrap of the ranking difference (7')
#
# Five differences are too few for an interval. Resample the rows instead.
#
# ✏️ **Exercise** · Write `paired_bootstrap(fp, metric, n_boot)`. Repeat `n_boot` times: inside each fold, draw
# as many rows as the fold has, with replacement (`rng.integers(0, n, n)`); compute the metric of both models
# **on the same drawn rows**; take the difference; average the five differences. Return the `n_boot` averages
# as an array. Use `rng = np.random.default_rng(U.SEED)`. The draws give the interval; the difference you report
# is still the one observed on the real rows, the mean of the fold differences of task 1.

# %%
def paired_bootstrap(fp: pd.DataFrame, metric, n_boot: int) -> np.ndarray:
    # BEGIN SOLUTION
    rng = np.random.default_rng(U.SEED)
    folds = [(g.no_show.to_numpy(), g.p_baseline.to_numpy(), g.p_challenger.to_numpy()) for _, g in fp.groupby("fold")]
    out = np.empty(n_boot)
    for b in range(n_boot):
        diffs = []
        for y, pb, pc in folds:
            i = rng.integers(0, len(y), len(y))
            diffs.append(metric(y[i], pc[i]) - metric(y[i], pb[i]))
        out[b] = np.mean(diffs)
    return out
    # END SOLUTION


# %%
def interval(name: str, metric, observed: float) -> tuple[float, float, float]:
    """The observed difference (mean of the fold differences) and the 95% percentile interval of the draws."""
    try:
        draws = paired_bootstrap(fp, metric, N_BOOT)
        got = (float(observed), *[float(v) for v in np.percentile(draws, [2.5, 97.5])])
    except NotImplementedError:
        got = tuple(U.reference(name))
    U.keep(name, list(got))
    return got


ap_mean, ap_low, ap_high = interval("d4_1_ap_interval", average_precision_score, ap_folds.difference.mean())
print(f"average precision, challenger minus baseline: {ap_mean:+.4f}, 95% interval {ap_low:+.4f} to {ap_high:+.4f}")
U.check(ap_low < ap_mean < ap_high, "the interval contains the observed difference")

# %% [markdown]
# 🔍 **Look at** whether the interval contains zero. If it does not, the challenger ranks better, beyond the
# noise of which rows happened to be in the folds. Whether "better" is worth anything is the next question.
#
# ## 3 · The same for the saving (5')
#
# The clinic stated its minimum effect in SAR, so compare in SAR: the saving per 1,000 appointments when the
# desk calls the top quarter of each model's list.

# %%
sav_folds = safe_table("d4_1_saving_folds", saving_top_quarter)
print(sav_folds.round(0))
sav_mean, sav_low, sav_high = interval("d4_1_saving_interval", saving_top_quarter, sav_folds.difference.mean())
print(f"saving per 1,000, challenger minus baseline: SAR {sav_mean:+,.0f}, 95% interval SAR {sav_low:+,.0f} to {sav_high:+,.0f}")

# %% [markdown]
# ## 4 · Against the minimum effect (4')
#
# A change of model costs engineering time, a review and a risk. The patient access manager will not approve one for less
# than the minimum saving in the cost table.
#
# ✏️ **Exercise** · Write `verdict(low, high, minimum)`. Return `"adopt"` when the whole interval is above the
# minimum, `"keep the baseline"` when the whole interval is below the minimum, and `"undecided"` otherwise.

# %%
def verdict(low: float, high: float, minimum: float) -> str:
    # BEGIN SOLUTION
    if low > minimum:
        return "adopt"
    if high < minimum:
        return "keep the baseline"
    return "undecided"
    # END SOLUTION


# %%
minimum = cost["minimum_saving_per_1000"]
try:
    decision = verdict(sav_low, sav_high, minimum)
except NotImplementedError:
    decision = U.reference("d4_1_verdict")
U.keep("d4_1_verdict", decision)
better = "does not contain zero: the challenger is better" if sav_low > 0 else "contains zero: no difference is shown"
print(f"interval SAR {sav_low:+,.0f} to {sav_high:+,.0f}; it {better}. Against the minimum of SAR {minimum}: {decision}")
U.check(decision in ("adopt", "keep the baseline", "undecided"), "the verdict is one of the three")
try:
    U.check(verdict(200, 400, 150) == "adopt" and verdict(-50, 100, 150) == "keep the baseline"
            and verdict(50, 300, 150) == "undecided", "the rule gives the right verdict on three made-up intervals")
except NotImplementedError:
    print("↪ verdict() is still empty: the rule was not checked")

# %% [markdown]
# Three verdicts, not two. "Better than zero" and "better by enough to act" are different claims, and
# "undecided" is an honest result: it says how much more data would settle it.
#
# ## 5 · The comparison memo (4')

# %%
memo = f"""# Comparison memo: boosted trees against logistic regression for the no-show model

**Question.** Does the challenger (boosted trees) beat the baseline (regularised logistic regression) by at least
SAR {minimum} per 1,000 appointments, the minimum effect set by the patient access manager?

**Method.** Both models read the same features and were scored on the same {len(fp):,} validation rows of five
time-ordered folds (months 11 to 20). Differences are paired: same rows, challenger minus baseline. Intervals are
95% percentile intervals from {N_BOOT} paired bootstrap resamples of rows within folds, seed {U.SEED}.

| | Baseline | Challenger | Difference | 95% interval |
|---|---|---|---|---|
| Average precision, mean of folds | {ap_folds.baseline.mean():.4f} | {ap_folds.challenger.mean():.4f} | {ap_mean:+.4f} | {ap_low:+.4f} to {ap_high:+.4f} |
| Saving per 1,000, top quarter called, SAR | {sav_folds.baseline.mean():,.0f} | {sav_folds.challenger.mean():,.0f} | {sav_mean:+,.0f} | {sav_low:+,.0f} to {sav_high:+,.0f} |

**Verdict.** {decision.capitalize()}. The interval for the saving {better}.

**Limits.** Rows of one patient are resampled independently, which makes the interval somewhat too narrow. The
folds are months 11 to 20; the test months were not used. One comparison was planned and one was run.

**Reproduce.** `labs/D4_1_paired_bootstrap.ipynb` on `labs/data/fold_predictions.csv.gz`.
"""
print(memo)
U.save("D4_1_comparison_memo.md", memo)

# %% [markdown]
# ## ✱ Stretch · Resample patients
#
# The rows of one patient are not independent. Resample `patient_id` values with replacement inside each fold
# and take all rows of each drawn patient. Is the interval wider? By how much?

# %% [markdown]
# ## Checkpoint
#
# 1. Why resample the same rows for both models? <details><summary>Answer</summary>Because the question is about
#    the difference. Rows that are hard for one model are mostly hard for the other; pairing removes that shared
#    noise and the interval of the difference becomes much narrower.</details>
# 2. The interval is SAR +40 to +260 and the minimum effect is SAR 150. What do you tell the manager?
#    <details><summary>Answer</summary>The challenger is better (the interval excludes zero), and it is not yet
#    shown to be better by enough. Undecided: more validation months would narrow the interval.</details>
# 3. You compare twenty challengers with the baseline and one interval excludes zero. What is that worth?
#    <details><summary>Answer</summary>Little. With twenty 95% intervals, about one excludes zero by chance
#    alone. Plan the comparisons before looking, and confirm a surprise winner on fresh rows.</details>
#
# **Carry forward.** `artifacts/D4_1_comparison_memo.md` is the evidence for the last course outcome and the
# model of the memo your capstone and your follow-up task ask for.
