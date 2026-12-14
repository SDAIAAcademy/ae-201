# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 1.3 · One pipeline inside cross-validation
#
# Day 1 · Session 3 (Features in a pipeline) · 25 min.
#
# You check the table, watch the usual shortcut fail a leakage test, then assemble imputation, encoding and
# scaling into one pipeline and run it inside time-ordered folds, so that no statistic is computed on held-out
# rows. The pipeline you finish with is the one every later lab uses.
#
# **AI policy: AI-off for your first attempt.** The pipeline is the core step of the day: write it yourself,
# then compare with an assistant's explanation if you want.
#
# **Reference state.** `U.modelling_table(history=False)` and the five time-ordered folds of `U.time_folds`.
#
# **Tasks**
# - [ ] 1 · Data checks: missing shares and impossible values (4')
# - [ ] 2 · The shortcut, and the leakage test that catches it (4')
# - [ ] 3 · Assemble the pipeline: impute, encode, scale (8')
# - [ ] 4 · Run it inside the folds (5')
# - [ ] 5 · Pass the leakage test; record the fold scores (4')
# - [ ] ✱ Stretch · Target encoding for the district, inside the pipeline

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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

raw = U.add_calendar(U.appointments())
table = U.modelling_table(history=False)
dev, test = U.dev_test(table)
folds = U.time_folds(dev)
NUMERIC, LOW, HIGH = U.NUMERIC, U.LOW, U.HIGH
print("numeric:", NUMERIC, "\nfew values:", LOW, "\nmany values:", HIGH)

# %% [markdown]
# ## 1 · Data checks before training (4')
#
# ✏️ **Exercise** · Write `data_checks(raw)`: a dictionary with `impossible_ages` (rows with an age above 110),
# `negative_lead` (rows booked after their appointment) and `duplicate_ids` (repeated `appointment_id`).

# %%
def data_checks(raw: pd.DataFrame) -> dict:
    # BEGIN SOLUTION
    return {"impossible_ages": int((raw.age > 110).sum()), "negative_lead": int((raw.lead_days < 0).sum()),
            "duplicate_ids": int(raw.appointment_id.duplicated().sum())}
    # END SOLUTION


# %%
try:
    found = data_checks(raw)
except NotImplementedError:
    found = U.reference("d1_3_checks")
U.keep("d1_3_checks", found)
print(found)
missing = (dev[NUMERIC + LOW + HIGH].isna().mean() * 100).round(1)
print("missing, % of development rows:", missing[missing > 0].to_dict())
print("distinct values:", {c: int(dev[c].nunique()) for c in LOW + HIGH})
by_clinic = (dev.distance_km.isna().groupby(dev.clinic).mean() * 100).round(0)
print("distance missing by clinic, %:", by_clinic.astype(int).to_dict())
U.check(found["impossible_ages"] > 0 and found["duplicate_ids"] == 0, "impossible ages exist; no identifier repeats")

# %% [markdown]
# 🔍 **Look at** three things. Ages above 110 are typing errors: the modelling table already turned them into
# missing values. `district` has more than 200 values. And distance is missing for a few percent of rows
# everywhere, except at one clinic. Missing values are not spread at random; remember that clinic on Day 3.
#
# ## 2 · The shortcut, and the test that catches it (4')
#
# The shortcut below prepares the whole table first (fills with the median of all rows, scales with the mean of
# all rows, makes dummy columns from all rows) and splits afterwards. Run it through the provided leakage test.

# %%
def shortcut_cv_predict(table: pd.DataFrame, folds) -> np.ndarray:
    X = table[NUMERIC].astype(float)
    X = X.fillna(X.median())                                   # the median of every row, held-out rows included
    X = (X - X.mean()) / X.std()                               # the same for the mean and the spread
    X = pd.concat([X, pd.get_dummies(table[LOW], dtype=float)], axis=1).to_numpy()
    y = table.no_show.to_numpy()
    out = []
    for tr, va in folds:
        out.append(LogisticRegression(C=0.1, max_iter=400).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1])
    return np.concatenate(out)


shortcut_passes = U.leakage_test(shortcut_cv_predict, dev, folds)
U.check(not shortcut_passes, "the shortcut fails the leakage test: held-out rows changed predictions they should not touch")

# %% [markdown]
# The test spoils half of one fold's validation rows with absurd values. Predictions for the *other*
# validation rows moved, so something the model uses was computed from held-out rows.
#
# ## 3 · Assemble the pipeline (8')
#
# ✏️ **Exercise** · Write `build_pipeline()`. It returns a `Pipeline` with two steps, `prepare` and `model`:
#
# - numeric columns: `SimpleImputer(strategy="median", add_indicator=True)`, then `StandardScaler()`
# - `LOW` columns: fill a missing value with the word `"missing"`, then `OneHotEncoder(handle_unknown="ignore")`
# - `HIGH` columns: the same fill, then
#   `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=150)`, which groups rare values
# - the model: `LogisticRegression(C=0.1, max_iter=400)`

# %%
def build_pipeline() -> Pipeline:
    # BEGIN SOLUTION
    fill = SimpleImputer(strategy="constant", fill_value="missing")
    prepare = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), NUMERIC),
        ("low", Pipeline([("fill", fill), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), LOW),
        ("high", Pipeline([("fill", fill), ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                                    min_frequency=150))]), HIGH),
    ])
    return Pipeline([("prepare", prepare), ("model", LogisticRegression(C=0.1, max_iter=400))])
    # END SOLUTION


# %%
try:
    pipe = build_pipeline()
except NotImplementedError:
    print("↪ using the reference pipeline (U.make_pipeline)")
    pipe = U.make_pipeline(U.logistic(), numeric=NUMERIC)
tr0 = dev.iloc[folds[0][0]]
fitted = pipe.fit(U.frame(tr0), tr0.no_show)
width = fitted[:-1].transform(U.frame(tr0.head(5))).shape[1]
print(f"fitted on {len(tr0):,} training rows of fold 1: {width} columns reach the model")
U.check(list(pipe.named_steps) == ["prepare", "model"] and U.pick(60, 20) < width < 260, "two steps; rare values were grouped")

# %% [markdown]
# `U.frame(df)` only makes sure a missing text value is a real missing value. Everything learnt from data
# (medians, means, the list of categories, which ones are rare) is learnt by `fit`, on the rows `fit` is given.
#
# ## 4 · Inside the folds (5')
#
# ✏️ **Exercise** · Write `cv_predict(table, folds)`: for each fold, fit a fresh pipeline on the training rows
# and predict the validation rows. Return the probabilities of all folds in one array, in fold order.

# %%
def cv_predict(table: pd.DataFrame, folds) -> np.ndarray:
    # BEGIN SOLUTION
    out = []
    for tr, va in folds:
        model = build_pipeline().fit(U.frame(table.iloc[tr]), table.no_show.iloc[tr])
        out.append(model.predict_proba(U.frame(table.iloc[va]))[:, 1])
    return np.concatenate(out)
    # END SOLUTION


# %%
def reference_cv_predict(table, folds):
    return U.oof(U.make_pipeline(U.logistic(), numeric=NUMERIC), table, folds).p.to_numpy()


try:
    p = cv_predict(dev, folds)
    mine = cv_predict
except NotImplementedError:
    print("↪ using the reference cross-validation")
    p, mine = reference_cv_predict(dev, folds), reference_cv_predict
va_all = np.concatenate([va for _, va in folds])
U.check(len(p) == len(va_all), "one probability per validation row")

# %% [markdown]
# ## 5 · The leakage test and the fold scores (4')

# %%
passes = U.leakage_test(mine, dev, folds)
U.check(passes, "the pipeline passes the leakage test")
y = dev.no_show.to_numpy()
sizes = np.cumsum([0] + [len(va) for _, va in folds])
rows = []
for k, (tr, va) in enumerate(folds, 1):
    pk = p[sizes[k - 1]:sizes[k]]
    rows.append({"fold": k, "validation months": f"{dev.month.iloc[va].min()}-{dev.month.iloc[va].max()}",
                 "training rows": len(tr), "base rate": y[va].mean(), "average precision": average_precision_score(y[va], pk)})
fold_table = pd.DataFrame(rows).set_index("fold")
U.keep("d1_3_folds", fold_table)
print(fold_table.round(3))
ap = fold_table["average precision"]
print(f"average precision over five folds: mean {ap.mean():.3f}, spread (standard deviation) {ap.std():.3f}")
U.save("D1_3_pipeline.md", "# Lab 1.3: logistic regression in the reference pipeline, booking columns only\n\n"
       + U.md(fold_table) + f"\n\nMean {ap.mean():.3f}, spread {ap.std():.3f}. Leakage test: passed.\n")

# %% [markdown]
# 🔍 **Look at** the base rate column next to the score. Later folds have more no-shows, and average precision
# rises with the base rate. A fold's score means something only next to its own floor.
#
# ## ✱ Stretch · Target encoding inside the pipeline
#
# Replace the one-hot step of `district` with `sklearn.preprocessing.TargetEncoder()`: each district becomes
# the (smoothed) no-show rate of its training rows. It must sit inside the pipeline, because it reads the target.
# Does the score move? Does the leakage test still pass?

# %% [markdown]
# ## Checkpoint
#
# 1. Where is the median that fills a missing age computed? <details><summary>Answer</summary>On the training
#    rows of each fold, by `fit`. Each fold has its own median.</details>
# 2. A district appears in validation that training never saw. What happens?
#    <details><summary>Answer</summary>With `handle_unknown="infrequent_if_exist"` it falls into the group of
#    rare values. Without that setting the encoder raises an error, which is what happens in production on the
#    first new district.</details>
# 3. The shortcut's score was almost the same as the pipeline's. Why insist?
#    <details><summary>Answer</summary>Here the leaked statistics are medians and means, which barely differ
#    between folds. The habit matters for the steps that read the target or rare values, where the same shortcut
#    inflates scores a lot, and in production the pipeline is the thing you ship.</details>
#
# **Carry forward.** The pipeline is `U.make_pipeline(model)` from now on. `artifacts/D1_3_pipeline.md`.
