# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 4.2 · A nested search
#
# Day 4 · Session 2 (Searching without fooling yourself) · 25 min.
#
# A search tries several settings and keeps the best. The best score of a search is the score of the best
# setting **plus the luck that made it the best**. You see that luck in isolation, then run a small search the
# honest way: settings are chosen on inner folds, and the chosen model is scored on outer folds the search
# never saw. Then you ask whether tuning bought anything.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.modelling_table()` with the slot hour among the features (the change kept in Lab 3.4)
# and `U.supplied_predictions()`. Nothing from Lab 4.1.
#
# **Tasks**
# - [ ] 1 · The untuned model on the outer folds (4')
# - [ ] 2 · A grid of six settings on inner folds (7')
# - [ ] 3 · The winner's curse: the best of forty equal models (4')
# - [ ] 4 · The nested estimate on the outer folds (6')
# - [ ] 5 · Tuned against untuned, with an interval (4')
# - [ ] ✱ Stretch · A random search with the same budget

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
from itertools import product
from sklearn.metrics import average_precision_score

table = U.modelling_table()
dev, test = U.dev_test(table)
outer = U.time_folds(dev, n=3)                       # validation blocks: months 15-16, 17-18, 19-20
GRID = [{"num_leaves": nl, "min_child_samples": mc} for nl, mc in product([7, 15, 31], [20, 100])]
y_dev = dev.no_show.to_numpy()


def boosted(**settings):
    return U.make_pipeline(U.boosted(**settings), numeric=U.WITH_HOUR, scale=False)


def score(pipe, train: pd.DataFrame, rows: pd.DataFrame) -> float:
    return float(average_precision_score(rows.no_show, U.fit_predict(pipe, train, rows)))


# %% [markdown]
# ## 1 · The untuned model on the outer folds (4')

# %%
untuned_p = [U.fit_predict(boosted(), dev.iloc[tr], dev.iloc[va]) for tr, va in outer]
untuned = [float(average_precision_score(y_dev[va], p)) for (tr, va), p in zip(outer, untuned_p)]
print("untuned (15 leaves, at least 40 rows per leaf):", [round(s, 4) for s in untuned], f"mean {np.mean(untuned):.4f}")

# %% [markdown]
# ## 2 · A grid of six settings on inner folds (7')
#
# The inner folds are cut from an outer fold's **training** rows only: `U.time_folds(train_part, n=2)`.
#
# ✏️ **Exercise** · Write `inner_search(train_part)`: for each of the six settings in `GRID`, the mean average
# precision over the two inner folds. Return a Series indexed by the position of the setting in `GRID`.

# %%
def inner_search(train_part: pd.DataFrame) -> pd.Series:
    # BEGIN SOLUTION
    inner = U.time_folds(train_part, n=2)
    means = []
    for settings in GRID:
        means.append(np.mean([score(boosted(**settings), train_part.iloc[tr], train_part.iloc[va]) for tr, va in inner]))
    return pd.Series(means, name="inner mean")
    # END SOLUTION


# %%
searches = []
for k, (tr, va) in enumerate(outer, 1):
    try:
        s = inner_search(dev.iloc[tr].reset_index(drop=True))
    except NotImplementedError:
        s = U.reference(f"d4_2_inner_{k}")
        s.index = [int(i) for i in s.index]
    searches.append(U.keep(f"d4_2_inner_{k}", s))
grid_table = pd.DataFrame(GRID).assign(**{f"outer fold {k}": s.to_numpy() for k, s in enumerate(searches, 1)})
print(grid_table.round(4))
print("spread between the best and the worst setting, per outer fold:", [round(float(s.max() - s.min()), 4) for s in searches])

# %% [markdown]
# 🔍 **Look at** how close the six settings are. When settings differ by less than the noise of the folds, the
# "winner" is partly decided by luck.
#
# ## 3 · The winner's curse, in isolation (4')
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
curse = U.keep("d4_2_curse", {"winner_on_selection": float(on_a[win]), "mean_on_selection": float(np.mean(on_a)),
                              "winner_on_fresh": float(on_b[win]), "mean_on_fresh": float(np.mean(on_b))})
print(f"months 17-18 (used to choose): the winner {curse['winner_on_selection']:.4f}, the average of forty {curse['mean_on_selection']:.4f} "
      f"-> looks {curse['winner_on_selection'] - curse['mean_on_selection']:+.4f} better")
print(f"months 19-20 (fresh):          the winner {curse['winner_on_fresh']:.4f}, the average of forty {curse['mean_on_fresh']:.4f} "
      f"-> is {curse['winner_on_fresh'] - curse['mean_on_fresh']:+.4f} better")
U.check(curse["winner_on_selection"] - curse["mean_on_selection"] > abs(curse["winner_on_fresh"] - curse["mean_on_fresh"]),
        "the winner's lead on the rows used to choose it does not carry over to fresh rows")

# %% [markdown]
# The winner's lead was selection, not skill. A search over real settings mixes the two; scoring the winner on
# rows the search never saw separates them.
#
# ## 4 · The nested estimate on the outer folds (6')
#
# ✏️ **Exercise** · Write `nested_fold(k)` for the outer fold number `k` (1 to 3): take the setting with the
# best inner mean in `searches[k - 1]`, fit it on **all** training rows of that outer fold, and return the
# chosen position in `GRID` and the probabilities for the outer validation rows.

# %%
def nested_fold(k: int) -> tuple[int, np.ndarray]:
    # BEGIN SOLUTION
    tr, va = outer[k - 1]
    best = int(searches[k - 1].idxmax())
    return best, U.fit_predict(boosted(**GRID[best]), dev.iloc[tr], dev.iloc[va])
    # END SOLUTION


# %%
tuned_p, chosen = [], []
for k, (tr, va) in enumerate(outer, 1):
    try:
        best, p = nested_fold(k)
    except NotImplementedError:
        print(f"↪ outer fold {k}: using the reference choice")
        best = int(searches[k - 1].idxmax())
        p = U.fit_predict(boosted(**GRID[best]), dev.iloc[tr], dev.iloc[va])
    chosen.append(best); tuned_p.append(p)
tuned = [float(average_precision_score(y_dev[va], p)) for (tr, va), p in zip(outer, tuned_p)]
naive = [float(s.max()) for s in searches]
nested = pd.DataFrame({"chosen setting": [str(GRID[c]) for c in chosen], "best inner score": naive,
                       "tuned, outer score": tuned, "untuned, outer score": untuned},
                      index=pd.Index([1, 2, 3], name="outer fold"))
U.keep("d4_2_nested", nested)
print(nested.round(4).to_string())
print(f"means: tuned {np.mean(tuned):.4f}, untuned {np.mean(untuned):.4f}")
U.check(len(set(chosen)) >= 1 and all(0 <= c < len(GRID) for c in chosen), "one setting was chosen per outer fold")

# %% [markdown]
# 🔍 **Look at** the "chosen setting" column: does the search pick the same setting each time? If not, the
# settings are near-equivalent. The inner scores and the outer scores are on different months, so do not
# subtract them; the fair comparison is tuned against untuned on the **same** outer rows.
#
# ## 5 · Tuned against untuned, with an interval (4')
#
# The same paired bootstrap as in Lab 4.1, on the outer validation rows.

# %%
rng = np.random.default_rng(U.SEED)
diffs = np.empty(U.pick(300, 100))
for i in range(len(diffs)):
    d = []
    for (tr, va), pt, pu in zip(outer, tuned_p, untuned_p):
        j = rng.integers(0, len(va), len(va))
        d.append(average_precision_score(y_dev[va][j], pt[j]) - average_precision_score(y_dev[va][j], pu[j]))
    diffs[i] = np.mean(d)
low, high = [float(v) for v in np.percentile(diffs, [2.5, 97.5])]
gain = U.keep("d4_2_gain", {"tuned": float(np.mean(tuned)), "untuned": float(np.mean(untuned)),
                            "difference": float(np.mean(tuned) - np.mean(untuned)), "low": low, "high": high})
print(f"tuned minus untuned: {gain['difference']:+.4f} average precision, 95% interval {low:+.4f} to {high:+.4f}")
finding = ("the search did not buy a difference the data can show" if low <= 0 <= high else
           "the tuned model is better" if low > 0 else "the tuned model is worse")
print("Finding:", finding)
U.save("D4_2_nested_search.md", "# Lab 4.2: a nested search over six settings\n\n" + U.md(nested, 4)
       + f"\n\nTuned minus untuned: {gain['difference']:+.4f}, 95% interval {low:+.4f} to {high:+.4f}. Finding: {finding}.\n")

# %% [markdown]
# ## ✱ Stretch · A random search with the same budget
#
# Replace the grid by six settings drawn at random from wider ranges (`num_leaves` from 4 to 63,
# `min_child_samples` from 10 to 200, `learning_rate` from 0.02 to 0.2 on a log scale). Same inner folds, same
# outer folds. Does the nested estimate move?

# %% [markdown]
# ## Checkpoint
#
# 1. A colleague reports "the best of 200 settings scored 0.47 in cross-validation". What is that number?
#    <details><summary>Answer</summary>An optimistic estimate: the maximum of 200 noisy scores. The honest
#    figure is the chosen setting's score on rows the search never used.</details>
# 2. Why are the inner folds cut from the outer training rows only?
#    <details><summary>Answer</summary>So that the outer validation rows play no part in choosing the setting.
#    They stand for the future, in which nothing can be tuned.</details>
# 3. The tuned model is 0.001 ahead with an interval that contains zero. What do you ship?
#    <details><summary>Answer</summary>The untuned model: nothing was shown, and the default settings are one
#    thing fewer to explain and to keep.</details>
#
# **Carry forward.** `artifacts/D4_2_nested_search.md`. The course keeps the untuned settings.
