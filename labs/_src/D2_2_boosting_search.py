# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 2.2 · Boosted trees and a nested search
#
# Day 2 · Session 2 (Boosted trees and an honest search) · 25 min.
#
# One deep tree memorises; a boosted model adds many shallow trees, each correcting the last. You read training
# against validation scores, put three models in one table over the same folds, and then tune the boosted
# model the honest way: the setting is chosen on inner folds, and the chosen model is scored on outer folds that
# the search never saw.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.modelling_table()`, `U.make_pipeline` and `U.supplied_predictions()`. Nothing from
# Lab 2.1.
#
# **Tasks**
# - [ ] 1 · One deep tree and a boosted model: training against validation (5')
# - [ ] 2 · The boosted model, tree by tree (4')
# - [ ] 3 · Three models on the same folds: mean and spread (5')
# - [ ] 4 · The winner's curse: the best of forty equal models (4')
# - [ ] 5 · A nested search: inner folds choose, outer folds score (7')
# - [ ] ✱ Stretch · Early stopping on a validation block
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
from itertools import product
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier

table = U.modelling_table()
dev, test = U.dev_test(table)
folds = U.time_folds(dev)
train, hold = U.last_block(dev)
print(f"floors (base rates): training {train.no_show.mean():.3f}, months 17 to 20 {hold.no_show.mean():.3f}")

# %% [markdown]
# ## 1 · One deep tree and a boosted model (5')
#
# ✏️ **Exercise** · Write `train_and_validation(model)`: put the model in `U.make_pipeline(model, scale=False)`
# (trees do not need scaling), fit on `train`, and return the average precision on `train` and on `hold`.

# %%
def train_and_validation(model) -> tuple[float, float]:
    # BEGIN SOLUTION
    pipe = U.make_pipeline(model, scale=False)
    return (float(average_precision_score(train.no_show, U.fit_predict(pipe, train, train))),
            float(average_precision_score(hold.no_show, U.fit_predict(pipe, train, hold))))
    # END SOLUTION


# %%
def safe(name, model):
    try:
        got = train_and_validation(model)
    except NotImplementedError:
        got = tuple(U.reference(name))
    U.keep(name, list(got))
    return got


tree = safe("d2_2_tree", DecisionTreeClassifier(random_state=U.SEED))
gb = safe("d2_2_boosted", U.boosted())
print(f"one unlimited tree:  training {tree[0]:.3f}, validation {tree[1]:.3f}")
print(f"boosted, 150 trees:  training {gb[0]:.3f}, validation {gb[1]:.3f}")
U.check(tree[0] > 0.95 and tree[1] < 0.30, "the tree is near perfect on training rows and near the floor on new ones")
U.check(gb[1] > tree[1] + 0.1, "many shallow trees beat one deep tree on new rows")

# %% [markdown]
# ## 2 · The boosted model, tree by tree (4')
#
# Fit 600 trees once and score the model after 25, 50, 100, 150, 300 and 600.

# %%
sizes = [25, 50, 100, 150, 300, 600]
big = U.make_pipeline(U.boosted(n_estimators=U.pick(600, 150)), scale=False).fit(U.frame(train), train.no_show)
Xt, Xh = big[:-1].transform(U.frame(train)), big[:-1].transform(U.frame(hold))
rows = []
for n in [s for s in sizes if s <= big.named_steps["model"].n_estimators]:
    rows.append({"trees": n,
                 "training": average_precision_score(train.no_show, big.named_steps["model"].predict_proba(Xt, num_iteration=n)[:, 1]),
                 "validation": average_precision_score(hold.no_show, big.named_steps["model"].predict_proba(Xh, num_iteration=n)[:, 1])})
by_trees = pd.DataFrame(rows).set_index("trees")
U.keep("d2_2_by_trees", by_trees)
print(by_trees.round(3))
U.check(by_trees.training.is_monotonic_increasing, "the training score rises with every batch of trees")

# %% [markdown]
# 🔍 **Look at** the validation column. Where does it stop rising? Trees added after that point only fit the
# training rows better. The course's setting is 150 trees at a learning rate of 0.05.
#
# ## 3 · Three models on the same folds (5')
#
# ✏️ **Exercise** · Write `row(name, pred)`: from out-of-fold predictions, a dictionary with `model`, the
# `mean` and the `spread` (standard deviation) of the average precision over the folds. `U.fold_scores(pred)`
# gives one score per fold.

# %%
def row(name: str, pred: pd.DataFrame) -> dict:
    # BEGIN SOLUTION
    s = U.fold_scores(pred)
    return {"model": name, "mean": float(s.mean()), "spread": float(s.std())}
    # END SOLUTION


# %%
preds = {"rule: channel and lead time": U.rule_oof(dev, folds),
         "logistic regression, C = 0.1": U.oof(U.make_pipeline(U.logistic()), dev, folds),
         "boosted trees, 150": U.oof(U.make_pipeline(U.boosted(), scale=False), dev, folds)}
try:
    results = pd.DataFrame([row(n, p) for n, p in preds.items()]).set_index("model")
except NotImplementedError:
    results = U.reference("d2_2_results")
U.keep("d2_2_results", results)
per_fold = pd.DataFrame({n: U.fold_scores(p) for n, p in preds.items()})
U.keep("d2_2_per_fold", per_fold)
print(per_fold.round(3).T)
print(results.round(3))
U.check(results["mean"].iloc[1] > results["mean"].iloc[0] + 0.05, "both models beat the rule by a wide margin")

# %% [markdown]
# 🔍 **Look at** the gap between the linear and the boosted model next to the spread. Is it larger than the
# fold-to-fold noise? Day 4 answers that properly, with a paired comparison.
#
# ## 4 · The winner's curse, in isolation (4')
#
# Take one model's validation probabilities and make forty copies, each with a little random noise added. In
# truth the forty are equally good. Pick the best of them on months 17 and 18, then score that winner on months
# 19 and 20, which took no part in the choice.

# %%
pred = U.supplied_predictions()
a, b = pred[pred.month <= 18], pred[pred.month >= 19]
rng = np.random.default_rng(U.SEED)
on_a, on_b = [], []
for _ in range(40):
    noise = rng.normal(0, 0.04, len(pred))
    on_a.append(average_precision_score(a.no_show, a.p_boosted + noise[: len(a)]))
    on_b.append(average_precision_score(b.no_show, b.p_boosted + noise[len(a):]))
win = int(np.argmax(on_a))
curse = U.keep("d2_2_curse", {"winner_on_selection": float(on_a[win]), "mean_on_selection": float(np.mean(on_a)),
                              "winner_on_fresh": float(on_b[win]), "mean_on_fresh": float(np.mean(on_b))})
print(f"months 17-18 (used to choose): the winner {curse['winner_on_selection']:.4f}, the average of forty {curse['mean_on_selection']:.4f} "
      f"-> looks {curse['winner_on_selection'] - curse['mean_on_selection']:+.4f} better")
print(f"months 19-20 (fresh):          the winner {curse['winner_on_fresh']:.4f}, the average of forty {curse['mean_on_fresh']:.4f} "
      f"-> is {curse['winner_on_fresh'] - curse['mean_on_fresh']:+.4f} better")
U.check(curse["winner_on_selection"] - curse["mean_on_selection"] > abs(curse["winner_on_fresh"] - curse["mean_on_fresh"]),
        "the winner's lead on the rows used to choose it does not carry over to fresh rows")

# %% [markdown]
# The winner's lead was selection, not skill. The same happens when a search keeps the best of its settings, and
# when a team re-reads the test set after each change: every look spends some of its honesty.
#
# ## 5 · A nested search (7')
#
# Three outer folds (validation months 15-16, 17-18, 19-20). Inside each, the search sees only the outer fold's
# **training** rows, cut again into two inner folds: `U.time_folds(train_part, n=2)`. Four settings.
#
# ✏️ **Exercise** · Write `nested_fold(tr, va)`: for each setting in `GRID`, the mean average precision over the
# two inner folds; then fit the best setting on **all** of `dev.iloc[tr]` and score it on `dev.iloc[va]`.
# Return the chosen position in `GRID`, the best inner mean, and the outer score.

# %%
outer = U.time_folds(dev, n=3)
GRID = [{"num_leaves": nl, "min_child_samples": mc} for nl, mc in product([7, 31], [20, 100])]


def score(settings: dict, fit_rows: pd.DataFrame, rows: pd.DataFrame) -> float:
    pipe = U.make_pipeline(U.boosted(**settings), scale=False)
    return float(average_precision_score(rows.no_show, U.fit_predict(pipe, fit_rows, rows)))


def nested_fold(tr, va) -> tuple[int, float, float]:
    # BEGIN SOLUTION
    part = dev.iloc[tr].reset_index(drop=True)
    inner = U.time_folds(part, n=2)
    means = [np.mean([score(s, part.iloc[i], part.iloc[j]) for i, j in inner]) for s in GRID]
    best = int(np.argmax(means))
    return best, float(means[best]), score(GRID[best], dev.iloc[tr], dev.iloc[va])
    # END SOLUTION


# %%
rows = []
for k, (tr, va) in enumerate(outer, 1):
    try:
        best, inner_best, outer_score = nested_fold(tr, va)
    except NotImplementedError:
        print(f"↪ outer fold {k}: using the reference result")
        r = U.reference("d2_2_nested").iloc[k - 1]
        best, inner_best, outer_score = int(r["grid position"]), r["best inner score"], r["tuned, outer score"]
        untuned = float(r["untuned, outer score"])  # from the same run, so that the two columns compare
    else:
        untuned = score({}, dev.iloc[tr], dev.iloc[va])
    rows.append({"grid position": best, "chosen setting": str(GRID[best]), "best inner score": inner_best,
                 "tuned, outer score": outer_score, "untuned, outer score": untuned})
nested = pd.DataFrame(rows, index=pd.Index([1, 2, 3], name="outer fold"))
U.keep("d2_2_nested", nested)
print(nested.round(4).to_string())
print(f"means: tuned {nested['tuned, outer score'].mean():.4f}, untuned {nested['untuned, outer score'].mean():.4f}")
U.check(len(nested) == 3, "one setting was chosen and scored per outer fold")
U.save("D2_2_models.md", "# Lab 2.2: three models, average precision over five time-ordered folds\n\n" + U.md(results)
       + "\n\nPer fold:\n\n" + U.md(per_fold) + "\n\n## A nested search over four settings\n\n" + U.md(nested, 4) + "\n")

# %% [markdown]
# 🔍 **Look at** the "chosen setting" column: does the search pick the same setting each time? A consistent
# choice is not yet a gain. Compare tuned with untuned on the **same** outer rows, never the inner score with
# the outer one. When the difference is smaller than the fold-to-fold spread, keep the defaults: one thing
# fewer to explain and to maintain.
#
# ## ✱ Stretch · Early stopping
#
# Hold out months 15 and 16 of `train` as a stopping block, fit with
# `callbacks=[lightgbm.early_stopping(30)]` and `eval_set`, and compare the number of trees it chooses with the
# table of task 2. The stopping block must not be the block you report on.

# %% [markdown]
# ## Checkpoint
#
# 1. Boosting with 600 trees has a higher training score than with 150 and a lower validation score. Which do
#    you ship? <details><summary>Answer</summary>150: the extra trees learn nothing that transfers, cost time,
#    and make the model more sensitive to next month's change.</details>
# 2. A colleague reports "the best of 200 settings scored 0.47 in cross-validation". What is that number?
#    <details><summary>Answer</summary>An optimistic estimate: the maximum of 200 noisy scores. The honest
#    figure is the chosen setting's score on rows the search never used.</details>
# 3. Why are the inner folds cut from the outer training rows only?
#    <details><summary>Answer</summary>So that the outer validation rows play no part in choosing the setting.
#    They stand for the future, in which nothing can be tuned.</details>
#
# **Carry forward.** `artifacts/D2_2_models.md`: the results table, and the nested search. The course keeps the
# untuned settings.
