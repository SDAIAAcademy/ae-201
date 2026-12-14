# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 2.1 · Five regularisation strengths
#
# Day 2 · Session 1 (Linear models and regularisation) · 25 min.
#
# A logistic regression has one dial that matters: the strength of its penalty. You turn it through five
# positions, score each on the time-ordered folds, plot validation score against strength and choose one. In
# scikit-learn the dial is `C`, and it runs backwards: a **smaller** `C` is a **stronger** penalty.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.modelling_table()` (history features included) and `U.make_pipeline`.
#
# **Tasks**
# - [ ] 1 · One strength: training against validation (5')
# - [ ] 2 · Five strengths over the time-ordered folds (7')
# - [ ] 3 · Plot validation score against strength (4')
# - [ ] 4 · Count the coefficients an L1 penalty sets to zero (5')
# - [ ] 5 · Choose the strength and say why (4')
# - [ ] ✱ Stretch · Switch scaling off and watch the penalty change meaning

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
from sklearn.metrics import average_precision_score, log_loss

table = U.modelling_table()
dev, test = U.dev_test(table)
folds = U.time_folds(dev)
train, hold = U.last_block(dev)
CS = [0.0001, 0.001, 0.01, 0.1, 10.0]

# %% [markdown]
# ## 1 · One strength: training against validation (5')
#
# ✏️ **Exercise** · Write `train_and_validation(C)`: fit `U.make_pipeline(U.logistic(C))` on `train` and return
# the average precision on `train` and on `hold`. `U.fit_predict(pipe, train, rows)` fits a fresh copy and
# returns probabilities for `rows`.

# %%
def train_and_validation(C: float) -> tuple[float, float]:
    # BEGIN SOLUTION
    pipe = U.make_pipeline(U.logistic(C))
    return (float(average_precision_score(train.no_show, U.fit_predict(pipe, train, train))),
            float(average_precision_score(hold.no_show, U.fit_predict(pipe, train, hold))))
    # END SOLUTION


# %%
try:
    one = train_and_validation(0.1)
except NotImplementedError:
    one = tuple(U.reference("d2_1_one"))
U.keep("d2_1_one", list(one))
print(f"C = 0.1: average precision on training rows {one[0]:.3f}, on months 17 to 20 {one[1]:.3f}")
print(f"base rates: training {train.no_show.mean():.3f}, months 17 to 20 {hold.no_show.mean():.3f}")
U.check(0.25 < one[0] < 0.6 and 0.25 < one[1] < 0.6, "both scores are well above their base rates")

# %% [markdown]
# 🔍 **Look at** the two numbers. A linear model on 30,000 rows barely overfits: the two scores sit on different
# rows with different base rates, so read each against its own floor.
#
# ## 2 · Five strengths over the folds (7')
#
# Two validation scores this time. **Average precision** judges the order of the patients. **Log loss** judges
# the probabilities themselves (lower is better; it punishes a confident wrong probability hard).
#
# ✏️ **Exercise** · Write `strength_curve(Cs)`: for each `C`, the mean over the five folds of the log loss and of
# the average precision. Use `pred = U.oof(pipe, dev, folds)`, then `U.fold_scores(pred, log_loss)` and
# `U.fold_scores(pred)`. Return a DataFrame indexed by `C` with the columns `log_loss` and `average_precision`.

# %%
def strength_curve(Cs) -> pd.DataFrame:
    # BEGIN SOLUTION
    rows = []
    for C in Cs:
        pred = U.oof(U.make_pipeline(U.logistic(C)), dev, folds)
        rows.append({"C": C, "log_loss": U.fold_scores(pred, log_loss).mean(),
                     "average_precision": U.fold_scores(pred).mean()})
    return pd.DataFrame(rows).set_index("C")
    # END SOLUTION


# %%
try:
    curve = strength_curve(CS)
except NotImplementedError:
    curve = U.reference("d2_1_curve")
    curve.index = [float(c) for c in curve.index]
    curve.index.name = "C"
U.keep("d2_1_curve", curve)
print(curve.round(4))
U.check(curve.log_loss.iloc[0] > curve.log_loss.min() + 0.005, "the strongest penalty underfits: its log loss is clearly worse")

# %% [markdown]
# ## 3 · Validation score against strength (4')

# %%
plt = U.style()
fig, ax = plt.subplots()
ax.plot(range(len(curve)), curve.log_loss, marker="o")
ax.set_xticks(range(len(curve)), [f"{c:g}" for c in curve.index])
ax.set_xlabel("C (left: strong penalty, right: weak penalty)"); ax.set_ylabel("log loss, mean of 5 folds (lower is better)")
U.savefig(fig, "D2_1_strength_curve.png")

# %% [markdown]
# 🔍 **Look at** the shape, and at the two columns of the table. On the left the penalty is so strong that
# every weight is pulled towards zero: the probabilities all sit near the base rate and the log loss is poor.
# Yet the average precision hardly moves, because shrinking every weight keeps the patients in almost the same
# order. A ranking score cannot see this dial well; a probability score can. To the right the curve flattens:
# with this many rows, a weak penalty costs little.
#
# ## 4 · What an L1 penalty does (5')
#
# The default penalty (L2) shrinks every coefficient. An L1 penalty sets the weak ones to exactly zero, which
# makes it a feature selector.
#
# ✏️ **Exercise** · Write `nonzero(C)`: fit `U.make_pipeline(U.logistic_l1(C))` on `train` and return how many
# coefficients are not zero (`pipe.named_steps["model"].coef_`).

# %%
def nonzero(C: float) -> int:
    # BEGIN SOLUTION
    pipe = U.make_pipeline(U.logistic_l1(C)).fit(U.frame(train), train.no_show)
    return int((pipe.named_steps["model"].coef_ != 0).sum())
    # END SOLUTION


# %%
try:
    kept = {C: nonzero(C) for C in [0.001, 0.01, 0.1]}
except NotImplementedError:
    kept = {float(k): v for k, v in U.reference("d2_1_nonzero").items()}
U.keep("d2_1_nonzero", kept)
total = U.make_pipeline(U.logistic()).fit(U.frame(train), train.no_show).named_steps["model"].coef_.size
print(f"coefficients kept by L1, out of {total}:", kept)
U.check(kept[0.001] < kept[0.01] < kept[0.1], "a stronger L1 penalty keeps fewer coefficients")

# %% [markdown]
# ## 5 · Choose the strength (4')
#
# Do not pick the best mean by reflex: differences in the third decimal are not differences. A sound habit:
# among the strengths that are as good as the best within a small tolerance, take the strongest penalty (the
# simplest model).
#
# ✏️ **Exercise** · Write `choose(curve, tolerance=0.001)`: the smallest `C` whose log loss is within
# `tolerance` of the lowest log loss.

# %%
def choose(curve: pd.DataFrame, tolerance: float = 0.001) -> float:
    # BEGIN SOLUTION
    return float(curve.index[curve.log_loss <= curve.log_loss.min() + tolerance].min())
    # END SOLUTION


# %%
try:
    chosen = choose(curve)
except NotImplementedError:
    chosen = U.reference("d2_1_chosen")
U.keep("d2_1_chosen", chosen)
print(f"chosen C = {chosen:g}: log loss {curve.log_loss[chosen]:.4f} (lowest {curve.log_loss.min():.4f} at C = {curve.log_loss.idxmin():g})")
pipe = U.make_pipeline(U.logistic(chosen)).fit(U.frame(train), train.no_show)
names = [n.split("__", 1)[1] for n in pipe[:-1].get_feature_names_out()]
coef = pd.Series(pipe.named_steps["model"].coef_[0], index=names)
top = coef.reindex(coef.abs().sort_values(ascending=False).index).head(8).round(3)
U.keep("d2_1_top", top)
print("largest coefficients (numeric columns are scaled, so sizes compare):")
print(top.to_string())
U.save("D2_1_regularisation.md", "# Lab 2.1: logistic regression at five strengths, means over five time-ordered folds\n\n"
       + U.md(curve, 4) + f"\n\nChosen C = {chosen:g}: the strongest penalty within 0.001 of the lowest log loss.\n")

# %% [markdown]
# 🔍 **Look at** the coefficients. After scaling, a numeric coefficient is the change in log-odds for one
# standard deviation of the column, so the sizes can be compared. Which column leads?
#
# ## ✱ Stretch · Scaling off
#
# Build the pipeline with `U.make_pipeline(U.logistic(0.001), scale=False)` and score it over the folds. The
# penalty now falls hardest on columns measured in small units. How far does the score fall?

# %% [markdown]
# ## Checkpoint
#
# 1. You set `C=0.0001` and the score drops. What happened? <details><summary>Answer</summary>The penalty is so
#    strong that every coefficient is pulled towards zero. The model underfits: it is close to predicting the
#    base rate for everyone.</details>
# 2. Why must the numeric columns be scaled before a penalised model? <details><summary>Answer</summary>The
#    penalty punishes the size of coefficients. A column in large units needs a small coefficient and escapes
#    the penalty; scaling puts every column on the same footing.</details>
# 3. Two strengths differ by 0.0004 in mean log loss. Which do you choose?
#    <details><summary>Answer</summary>They are indistinguishable. Take the simpler one (the stronger penalty)
#    and say that the choice is a convention, not a finding.</details>
#
# **Carry forward.** `artifacts/D2_1_regularisation.md`. The course's logistic model, `U.logistic()`, keeps
# `C=0.1`, fixed in Lab 1.3 before this curve existed. Compare its log loss with the best in your table: is the
# difference worth a change? Day 4 gives you the tool to answer that properly.
