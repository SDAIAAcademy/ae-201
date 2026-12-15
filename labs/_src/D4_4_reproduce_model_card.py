# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 4.4 · Reproduce, review, model card
#
# Day 4 · Session 4 (Reproduce, review and a model card) · 25 min.
#
# A result that only its author can produce is an anecdote. You check the environment against the lock file,
# run the course's script twice and from a clean clone, review a notebook a colleague sends you, and only then
# open the test months, once. The numbers go into the model card of this version: what the model is for, where it
# fails, what changed since the last version and who is harmed by each kind of error. Last, you choose your
# capstone dataset.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** The repository itself: `reproduce.py`, `uv.lock`, `data/` and `capstone/datasets.json`.
#
# **Tasks**
# - [ ] 1 · The environment against the lock file (3')
# - [ ] 2 · Run twice, then from a clean clone (5')
# - [ ] 3 · Review a received notebook in order (5')
# - [ ] 4 · Open the test set once; the model card of this version (9')
# - [ ] 5 · Choose the capstone dataset (3')
# - [ ] ✱ Stretch · Change the seed: how far do the numbers move?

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
import json, shutil, tempfile, tomllib
from importlib.metadata import PackageNotFoundError, version

LABS = Path.cwd()
PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm"]

# %% [markdown]
# ## 1 · The environment against the lock file (3')
#
# `uv.lock` records the exact version of every package the course was built with. `uv sync --locked` installs
# exactly those. In Colab the versions are Colab's, so expect differences there and write them down.
#
# ✏️ **Exercise** · Write `compare_versions(locked, names)`: a DataFrame with one row per package name and the
# columns `locked` (from the dictionary `locked`), `installed` (`version(name)`) and `same`.

# %%
locked = {p["name"]: p["version"] for p in tomllib.loads((LABS / "uv.lock").read_text(encoding="utf-8"))["package"]}


def compare_versions(locked: dict, names: list[str]) -> pd.DataFrame:
    # BEGIN SOLUTION
    rows = [{"package": n, "locked": locked.get(n), "installed": version(n)} for n in names]
    out = pd.DataFrame(rows).set_index("package")
    out["same"] = out.locked == out.installed
    return out
    # END SOLUTION


# %%
try:
    env = compare_versions(locked, PACKAGES)
except NotImplementedError:
    env = pd.DataFrame([{"package": n, "locked": locked.get(n), "installed": version(n)} for n in PACKAGES]).set_index("package")
    env["same"] = env.locked == env.installed
print(env.to_string())
print(f"Python {sys.version.split()[0]}; {len(locked)} packages in the lock file; seed {U.SEED}")
if not env.same.all():
    print("The environment differs from the lock file: results may differ in the last decimals. Say so in your record.")
U.check(env.installed.notna().all(), "every package of the course is installed and its version is recorded")

# %% [markdown]
# ## 2 · Run twice, then from a clean clone (5')
#
# `reproduce.py` goes from the raw export to the results table: features, three models, five time-ordered
# folds. `run_script` runs it in a folder and returns what it wrote.

# %%
def run_script(folder: Path, *args: str) -> dict:
    """Run reproduce.py in `folder` with this Python and return the results it wrote."""
    out = Path(tempfile.mkdtemp()) / "results.json"
    done = subprocess.run([sys.executable, "reproduce.py", "--out", str(out), *args], cwd=folder,
                          capture_output=True, text=True, encoding="utf-8")
    if done.returncode != 0:
        raise RuntimeError(done.stderr[-2000:])
    return json.loads(out.read_text(encoding="utf-8"))


first = run_script(LABS)
second = run_script(LABS)
for name, r in first["folds"].items():
    print(f"{name:30} average precision {r['mean']:.4f} (spread {r['spread']:.4f}), saving SAR {r['saving_top_quarter']:,.0f}")

# %% [markdown]
# ✏️ **Exercise** · Write `largest_difference(a, b)`: the largest absolute difference between the fold scores
# (`["folds"][model]["average_precision"]`, a list of five numbers per model) of two result dictionaries.

# %%
def largest_difference(a: dict, b: dict) -> float:
    # BEGIN SOLUTION
    return float(max(abs(x - y) for m in a["folds"] for x, y in zip(a["folds"][m]["average_precision"],
                                                                    b["folds"][m]["average_precision"])))
    # END SOLUTION


# %%
def reference_difference(a, b):
    return float(max(abs(x - y) for m in a["folds"] for x, y in zip(a["folds"][m]["average_precision"],
                                                                    b["folds"][m]["average_precision"])))


try:
    largest_difference(first, second)
    diff = largest_difference
except NotImplementedError:
    print("↪ using the reference comparison")
    diff = reference_difference
d12 = diff(first, second)
print(f"two runs, same seed, same folder: largest difference in a fold score = {d12:.6f}")
U.check(d12 < 1e-6, "the same seed gives the same numbers twice")

# %% [markdown]
# Your working folder holds files that are not in the repository: outputs, caches, things you edited. A clean
# clone has only what a reviewer gets. If the numbers come back from there, they are in the repository.

# %%
def clean_clone() -> tuple[Path, str]:
    """Clone the repository this notebook lives in into a new temporary folder; return its labs folder."""
    tmp = Path(tempfile.mkdtemp())
    try:
        root = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=LABS, capture_output=True, text=True, check=True).stdout.strip()
        subprocess.run(["git", "clone", "-q", root, str(tmp / "clone")], check=True, capture_output=True)
        return tmp / "clone" / "labs", "a git clone of the last commit"
    except (OSError, subprocess.CalledProcessError):
        # no git here, or the folder is not a repository: copy only the files the script needs
        target = tmp / "copy"
        (target / "data").mkdir(parents=True)
        for name in ["clinics.py", "reproduce.py", "data/appointments.csv.gz", "data/columns.csv", "data/cost_table.json"]:
            shutil.copy(LABS / name, target / name)
        return target, "a copy of the five files the script reads (git was not available)"


clone_labs, how = clean_clone()
third = run_script(clone_labs)
d13 = diff(first, third)
shutil.rmtree(clone_labs.parent if clone_labs.name == "labs" else clone_labs, ignore_errors=True)
print(f"clean folder: {how}")
print(f"working folder against clean folder: largest difference in a fold score = {d13:.6f}")
record = U.keep("d4_4_record", {"folds": first["folds"], "same_twice": d12, "clean": d13})
U.check(d13 < 1e-6, "the clean folder gives the same numbers as the working folder")

# %% [markdown]
# 🔍 **Look at** what this proves and what it does not. Same code, same data, same seed, same environment: same
# numbers. A reviewer on another machine with `uv sync --locked` should agree to the fourth decimal or better;
# a different library version may not. If the check fails after you changed a file, commit and run again: a
# clone holds the last commit, not your unsaved work.
#
# ## 3 · Review a received notebook in order (5')
#
# A colleague at another clinic network sends the notebook below and asks whether they can report its score.
# Read it in a fixed order, because each stage can spoil every stage after it: **rows** (who is in the table),
# **split** (what the validation rows stand for), **preparation** (what was learnt from which rows),
# **tuning** (which rows chose the settings), **metric** (whether the number answers the decision).
#
# ```python
# df = pd.read_csv("appointments.csv")                     # every booking, same-day ones included
# X = pd.get_dummies(df.drop(columns=["no_show"]))         # billed_sar and waiting_minutes stay in
# X = StandardScaler().fit_transform(X)
# X, y = SMOTE(random_state=0).fit_resample(X, df.no_show)  # balance the classes to 50/50
# X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
# best = max(grid, key=lambda g: accuracy_score(y_te, fit(g, X_tr, y_tr).predict(X_te)))
# print("accuracy", accuracy_score(y_te, fit(best, X_tr, y_tr).predict(X_te)))   # 0.94
# ```
#
# ✏️ **Exercise** · Write `review()`: a dictionary with the keys `rows`, `split`, `preparation`, `tuning` and
# `metric`, in that order, each with the first problem you find at that stage and what to do instead.

# %%
def review() -> dict:
    # BEGIN SOLUTION
    return {
        "rows": "Same-day bookings are in, and billed_sar and waiting_minutes are recorded after the visit: keep only "
                "rows and columns that exist the evening before.",
        "split": "A random split mixes the months: split by time, because the model will score months after the ones "
                 "it learnt from.",
        "preparation": "Scaling and SMOTE run on all rows before the split, so validation rows are partly synthetic "
                       "copies of training rows: fit preparation inside the pipeline, on training rows only.",
        "tuning": "The grid is chosen on the same rows that report the score: tune on inner folds, report on rows "
                  "the search never saw.",
        "metric": "Accuracy on balanced synthetic rows says nothing about a 20% outcome and a desk with limited "
                  "calls: report average precision and the saving at the desk's capacity.",
    }
    # END SOLUTION


# %%
try:
    found = review()
except NotImplementedError:
    found = U.reference("d4_4_review")
U.keep("d4_4_review", found)
for k, v in found.items():
    print(f"{k:12} {v}")
U.check(list(found) == ["rows", "split", "preparation", "tuning", "metric"] and all(len(v) > 30 for v in found.values()),
        "one finding per stage, in the order of the review")

# %% [markdown]
# Report the first problem at each stage and stop judging the number: after the rows stage fails, no score from
# this notebook can be reported. The review note goes back to the author with what to change, stage by stage.
#
# ## 4 · Open the test set once; the model card of this version (9')
#
# Months 21 to 24 have been closed all week. Every choice is made: features, models, settings. Now score them,
# once. Whatever comes out goes into the card unchanged.

# %%
saved = Path(tempfile.mkdtemp()) / "noshow.joblib"
final = run_script(LABS, "--test", "--save", str(saved))
test = final["test"]
for name in first["folds"]:
    t = test[name]
    print(f"{name:30} test: average precision {t['average_precision']:.4f}, ROC AUC {t['roc_auc']:.4f}, saving SAR {t['saving_top_quarter']:,.0f}")
by_clinic = pd.Series(test["boosted trees, by clinic (roc_auc)"])
print(f"test base rate {test['base_rate']:.3f}; weakest clinic on the test months: {by_clinic.idxmin()} ({by_clinic.min():.3f}), strongest {by_clinic.idxmax()} ({by_clinic.max():.3f})")
U.keep("d4_4_test", test)

# %% [markdown]
# The same run saved the fitted pipeline as one file. Preparation and model travel together: whoever loads the
# file can score a raw row, with nothing to re-implement. (A file written by `joblib` is code as well as data:
# load only files you produced yourself.)

# %%
import joblib

model = joblib.load(saved)
tomorrow = U.modelling_table().tail(3)
print("three appointments scored by the loaded pipeline:", np.round(model.predict_proba(U.frame(tomorrow))[:, 1], 3))
print(f"the file: {saved.name}, {saved.stat().st_size / 1024:.0f} KB")

# %% [markdown]
# ✏️ **Exercise** · Write `harms()`: a dictionary with two keys, `"missed no-show"` and `"needless call"`. For
# each, one sentence that says who is harmed and how. Think beyond the clinic's revenue.

# %%
def harms() -> dict:
    # BEGIN SOLUTION
    return {
        "missed no-show": "The slot stays empty: the clinic loses the visit, and a patient on the waiting list "
                          "loses an appointment they could have had; patients of a clinic where the model ranks "
                          "badly carry more of this.",
        "needless call": "A patient who was coming is interrupted and may feel distrusted; the desk spends a call "
                         "it could have made to someone at risk; groups that are flagged more often get more of "
                         "these calls.",
    }
    # END SOLUTION


# %%
try:
    who = harms()
except NotImplementedError:
    who = U.reference("d4_4_harms")
U.keep("d4_4_harms", who)
b, g = first["folds"]["logistic regression"], first["folds"]["boosted trees"]
card = f"""# Model card: no-show risk for reminder calls

**Version.** noshow-2 (boosted trees with the slot hour), seed {U.SEED}, trained on months 1 to 20.
**Status.** Draft for review by the medical director and the data protection officer. Not in production.

## Changes from the previous version
noshow-1 (Day 2) had no slot hour. noshow-2 adds it after the error analysis of Lab 3.3 (ranking at C4-2 repaired,
no other slice worse by more than 0.02). Open before noshow-3: the label note of Lab 3.4 (two desks code late
cancellations as attended) and the challenger notes of Labs 4.2 and 4.3. Each version keeps its own card.

## Intended use
Rank tomorrow's booked appointments in a private network of family clinics (the case organisation) by the risk
of a no-show, the evening before, so that the reminder-call desk calls the patients at highest risk. One
prediction per appointment booked at least one day ahead.

## Not for
Refusing, delaying or overbooking an appointment; any decision about care; same-day bookings; patients of
organisations other than the one the data come from.

## Data
60,000 synthetic appointments over 24 months (fixed seed {U.SEED}); 48,359 are scorable. Features: lead time,
slot hour, weekday, clinic, service, booking channel, doctor, district, insurer, age, distance, chronic
condition, agreement to text messages, and three history features computed from earlier appointments only.
Not used: nationality group, sex, the patient identifier, anything recorded after the appointment.

## Validation
Five time-ordered folds (months 11 to 20), each trained on every earlier month. Test: months 21 to 24, opened
once, after every choice was made.

| | Folds: average precision (spread) | Test: average precision | Test: ROC AUC | Test: saving per 1,000, SAR |
|---|---|---|---|---|
| Rule: channel and lead time | {first['folds']['rule: channel and lead time']['mean']:.3f} ({first['folds']['rule: channel and lead time']['spread']:.3f}) | {test['rule: channel and lead time']['average_precision']:.3f} | {test['rule: channel and lead time']['roc_auc']:.3f} | {test['rule: channel and lead time']['saving_top_quarter']:,.0f} |
| Logistic regression | {b['mean']:.3f} ({b['spread']:.3f}) | {test['logistic regression']['average_precision']:.3f} | {test['logistic regression']['roc_auc']:.3f} | {test['logistic regression']['saving_top_quarter']:,.0f} |
| Boosted trees | {g['mean']:.3f} ({g['spread']:.3f}) | {test['boosted trees']['average_precision']:.3f} | {test['boosted trees']['roc_auc']:.3f} | {test['boosted trees']['saving_top_quarter']:,.0f} |

Base rate in the test months: {test['base_rate']:.3f}. Saving: against calling nobody, when the desk calls the
quarter of patients with the highest scores.

## Where it is weaker
ROC AUC by clinic on the test months ranges from {by_clinic.min():.3f} ({by_clinic.idxmin()}) to {by_clinic.max():.3f}
({by_clinic.idxmax()}). First appointments have no history: expect the ranking for new patients to be weaker
(Lab 2.3). The booking app changed in month 15; a further change would need retraining.

## Who is harmed by each error
- **Missed no-show.** {who['missed no-show']}
- **Needless call.** {who['needless call']}

## Limits of this validation
Synthetic data. One organisation. Probabilities must be recalibrated on recent months before a cost threshold is
used (Lab 3.2). Intervals treat a patient's rows as independent (Lab 4.1). The effect of a call (three in ten)
is the desk's figure, not measured here.

## Reproduce
`uv sync --locked`, then `uv run --locked python reproduce.py --test` in `labs/`. Seed {U.SEED}. Two runs and a
clean clone agreed to {max(d12, d13):.6f} in every fold score. `--save` writes the fitted pipeline as one file.
"""
U.save("D4_4_model_card.md", card)
U.check(all(len(v) > 40 for v in who.values()), "each kind of error names who is harmed")

# %% [markdown]
# ## 5 · Choose the capstone dataset (3')
#
# Three synthetic datasets are supplied in `capstone/`. Each has a target, repeated entities, time, missing
# values and planted leakage. An approved public dataset is the fourth option.
#
# ✏️ **Exercise** · Write `my_choice()`: the key of the dataset you choose and one line on why.

# %%
datasets = json.loads((LABS / "capstone" / "datasets.json").read_text(encoding="utf-8"))
for key, d in datasets.items():
    print(f"{key}: {d['organisation']}. {d['question']} ({d['rows']:,} rows; target `{d['target']}`)")


def my_choice() -> tuple[str, str]:
    # BEGIN SOLUTION
    return "gym_renewals", "a decision with two unequal costs, like the reminder calls, in a sector I do not know"
    # END SOLUTION


# %%
try:
    key, why = my_choice()
except NotImplementedError:
    key, why = next(iter(datasets)), "the first on the list (not chosen yet)"
U.check(key in datasets or key == "public", "the choice is one of the three datasets, or \"public\"")
d = datasets.get(key, {})
plan = (f"# Capstone choice\n\nDataset: {key}. Why: {why}.\n\n" + (
    f"- Organisation: {d['organisation']}\n- Question: {d['question']}\n- Target: `{d['target']}`; entity: `{d['entity']}`; "
    f"time column: `{d['time']}`\n- Decision and costs: {d['decision']}\n" if d else "- A public dataset: get it approved by the trainer today.\n")
    + "\nBefore Day 5 write, for this dataset: the target, the unit and the moment; the baseline; the validation "
      "scheme and why; where you expect leakage.\n")
print(plan)
U.save("D4_4_capstone_choice.md", plan)

# %% [markdown]
# ## ✱ Stretch · Change the seed
#
# Run `run_script(LABS, "--seed", "7")` and compare with `first`. The seed changes how the boosted model samples
# rows and columns. How far do the fold scores move? That movement is noise your comparisons must exceed.

# %% [markdown]
# ## Checkpoint
#
# 1. Why open the test months only now? <details><summary>Answer</summary>Every earlier look would have turned
#    them into validation data: choices made after seeing them make their score optimistic. They can tell the
#    truth once.</details>
# 2. The clean clone gives different numbers from your working folder. Name two likely causes.
#    <details><summary>Answer</summary>A file you changed and did not commit; a data or helper file that git
#    ignores or that was never added. Less often: an unpinned package or a missing seed.</details>
# 3. What belongs in a model card that a results table does not hold? <details><summary>Answer</summary>The
#    intended use and the uses it is not for, the data and what was left out, where the model is weaker, who is
#    harmed by each error, the limits of the validation, and what changed since the previous version.</details>
#
# **Carry forward.** `artifacts/D4_4_model_card.md` and `D4_4_capstone_choice.md` open the capstone day.
