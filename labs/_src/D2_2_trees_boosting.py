# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 2.2 · A forest and a boosted model
#
# Day 2 · Session 2 (Trees and boosting) · 25 min.
#
# One deep tree memorises. A forest averages many deep trees; a boosted model adds many shallow ones, each
# correcting the last. You train all three, read training against validation scores, then put the rule baseline,
# the linear model and the boosted model in one table over the same folds.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.modelling_table()` and `U.make_pipeline`. Nothing from Lab 2.1.
#
# **Tasks**
# - [ ] 1 · One deep tree: training against validation (4')
# - [ ] 2 · A random forest: the same two scores (6')
# - [ ] 3 · A boosted model, tree by tree (7')
# - [ ] 4 · Three models on the same folds: mean and spread (4')
# - [ ] 5 · Importance two ways: gain and permutation (4')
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
    while not Path("rayhan.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
import rayhan as U
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier

table = U.modelling_table()
dev, test = U.dev_test(table)
folds = U.time_folds(dev)
train, hold = U.last_block(dev)
print(f"floors (base rates): training {train.no_show.mean():.3f}, months 17 to 20 {hold.no_show.mean():.3f}")

# %% [markdown]
# ## 1 · One deep tree (4')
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
print(f"one unlimited tree:  training {tree[0]:.3f}, validation {tree[1]:.3f}")
U.check(tree[0] > 0.95 and tree[1] < 0.30, "the tree is near perfect on training rows and near the floor on new ones")

# %% [markdown]
# ## 2 · A random forest (6')
#
# ✏️ **Exercise** · Write `forest()`: a `RandomForestClassifier` with 200 trees (`U.pick(200, 40)` so that
# quick mode stays quick), `min_samples_leaf=5`, `max_features="sqrt"`, `n_jobs=-1`, `random_state=U.SEED`.

# %%
from sklearn.ensemble import RandomForestClassifier


def forest():
    # BEGIN SOLUTION
    return RandomForestClassifier(n_estimators=U.pick(200, 40), min_samples_leaf=5, max_features="sqrt",
                                  n_jobs=-1, random_state=U.SEED)
    # END SOLUTION


# %%
try:
    rf_model = forest()
except NotImplementedError:
    rf_model = U.forest()
rf = safe("d2_2_forest", rf_model)
print(f"random forest:       training {rf[0]:.3f}, validation {rf[1]:.3f}")
U.check(rf[1] > tree[1] + 0.05, "averaging many trees beats one tree on new rows")

# %% [markdown]
# 🔍 **Look at** the forest's training score: still far above validation. A forest's trees each overfit; the
# average does not. For a forest, a large gap is normal and the validation score is the one to read.
#
# ## 3 · A boosted model, tree by tree (7')
#
# Boosting adds shallow trees one at a time. Fit 600 and score the model after 25, 50, 100, 150, 300 and 600.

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
gb = safe("d2_2_boosted", U.boosted())
print(f"boosted, 150 trees:  training {gb[0]:.3f}, validation {gb[1]:.3f}")
U.check(by_trees.training.is_monotonic_increasing, "the training score rises with every batch of trees")

# %% [markdown]
# 🔍 **Look at** the validation column. Where does it stop rising? Trees added after that point only fit the
# training rows better. The course's setting is 150 trees at a learning rate of 0.05.
#
# ## 4 · Three models on the same folds (4')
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
U.save("D2_2_models.md", "# Lab 2.2: three models, average precision over five time-ordered folds\n\n" + U.md(results)
       + "\n\nPer fold:\n\n" + U.md(per_fold) + "\n")

# %% [markdown]
# 🔍 **Look at** the gap between the linear and the boosted model next to the spread. Is it larger than the
# fold-to-fold noise? Day 4 answers that properly, with a paired comparison.
#
# ## 5 · Importance, two ways (4')
#
# **Gain** importance asks the trees which columns their splits used. **Permutation** importance shuffles one
# column of the validation rows and measures how far the score falls.

# %%
fitted = U.make_pipeline(U.boosted(), scale=False).fit(U.frame(train), train.no_show)
names = [n.split("__", 1)[1] for n in fitted[:-1].get_feature_names_out()]
gain = pd.Series(fitted.named_steps["model"].booster_.feature_importance(importance_type="gain"), index=names)
gain = (gain / gain.sum()).sort_values(ascending=False)
cols = U.NUMERIC + U.HISTORY + U.LOW + U.HIGH
sample = hold.sample(U.pick(4000, 1500), random_state=U.SEED)
perm = permutation_importance(fitted, U.frame(sample)[cols], sample.no_show, scoring="average_precision",
                              n_repeats=3, random_state=U.SEED)
perm = pd.Series(perm.importances_mean, index=cols).sort_values(ascending=False)
U.keep("d2_2_gain", gain.head(6).round(3))
U.keep("d2_2_permutation", perm.head(6).round(4))
print("share of gain, top 6 encoded columns:"); print(gain.head(6).round(3).to_string())
print("fall in average precision when shuffled, top 6 original columns:"); print(perm.head(6).round(4).to_string())
U.check(perm.index[0] == "prior_no_show_rate", "the patient's earlier no-show rate matters most to the score")

# %% [markdown]
# 🔍 **Look at** where the two lists disagree. Gain is computed on training rows and favours columns with many
# possible split points; permutation is computed on validation rows and measures what the score needs. Neither
# says that a column *causes* no-shows.
#
# ## ✱ Stretch · Early stopping
#
# Hold out months 15 and 16 of `train` as a stopping block, fit with
# `callbacks=[lightgbm.early_stopping(30)]` and `eval_set`, and compare the number of trees it chooses with the
# table of task 3. The stopping block must not be the block you report on.

# %% [markdown]
# ## Checkpoint
#
# 1. A forest scores 0.95 on training rows and 0.40 on validation. Is it broken?
#    <details><summary>Answer</summary>No. Each tree fits its sample closely; the average generalises. Judge a
#    forest by its validation score.</details>
# 2. Boosting with 600 trees has a higher training score than with 150 and a lower validation score. Which do
#    you ship? <details><summary>Answer</summary>150: the extra trees learn nothing that transfers, cost time,
#    and make the model more sensitive to next month's change.</details>
# 3. `distance_km` has a high gain and a permutation importance near zero. What might explain it?
#    <details><summary>Answer</summary>A continuous column offers many split points, so trees use it often to
#    fit training rows (it almost identifies a patient). On new rows those splits carry little.</details>
#
# **Carry forward.** `artifacts/D2_2_models.md`: the results table with mean and spread for three models.
