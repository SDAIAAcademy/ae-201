# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 4.2 · Challengers from a tool and a vendor
#
# Day 4 · Session 2 (Automated and pretrained challengers on equal terms) · 25 min.
#
# Two challengers arrive without anyone on the team writing a model. An automated tool tries several model
# families and reports a leaderboard; a vendor offers a pretrained no-show model and a figure from its brochure.
# Each is compared with the champion on equal terms: the same rows, the same features, the same metric, and a
# paired interval. Then you write what you would adopt.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.modelling_table()` with the slot hour among the features (the change kept in Lab
# 3.3), `U.auto_challenger` (a readable stand-in for an automated tool) and `U.vendor_scores()`. The champion
# is the boosted model with the course's settings.
#
# **Tasks**
# - [ ] 1 · The automated challenger with its defaults (5')
# - [ ] 2 · The same rows, features and metric as the champion (6')
# - [ ] 3 · A paired interval for the difference (4')
# - [ ] 4 · A vendor's claim, checked on your months (6')
# - [ ] 5 · The challenger note (4')
# - [ ] ✱ Stretch · Give the tool the same budget as the champion's search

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
from sklearn.metrics import average_precision_score, roc_auc_score

table = U.modelling_table()
dev, test = U.dev_test(table)
train, hold = U.last_block(dev)                  # months 1 to 16 to fit, months 17 to 20 to compare
print(f"fit on {len(train):,} appointments, compare on {len(hold):,}")

# %% [markdown]
# ## 1 · The automated challenger with its defaults (5')
#
# Read the docstring of `U.auto_challenger` first: what does it hold out, what does it fit, how does it rank?
# Then run it on the training months with its defaults.

# %%
p_auto, board = U.auto_challenger(train, hold)
U.keep("d4_2_board", board[["model", "own score", "in blend"]])
print(board[["model", "own score", "in blend"]].round(4).to_string(index=False))

# %% [markdown]
# 🔍 **Look at** where the `own score` comes from: a random fifth of months 1 to 16, mixed across time and
# patients. It is the tool's answer to a question nobody at the clinic asked. It cannot be set beside the
# champion's score on months 17 to 20.
#
# ## 2 · The same rows, features and metric (6')
#
# The champion is fitted on the same training months with the same features.
#
# ✏️ **Exercise** · Write `equal_terms(y, p_champion, p_challenger)`: the average precision of each on the same
# rows and the difference (challenger minus champion).

# %%
champion = U.make_pipeline(U.boosted(), numeric=U.WITH_HOUR, scale=False)
p_champ = U.fit_predict(champion, train, hold)
y = hold.no_show.to_numpy()


def equal_terms(y, p_champion, p_challenger) -> tuple[float, float, float]:
    # BEGIN SOLUTION
    a = float(average_precision_score(y, p_champion))
    b = float(average_precision_score(y, p_challenger))
    return a, b, b - a
    # END SOLUTION


# %%
try:
    terms = equal_terms(y, p_champ, p_auto)
except NotImplementedError:
    terms = tuple(U.reference("d4_2_terms"))
U.keep("d4_2_terms", list(terms))
print(f"months 17 to 20: champion {terms[0]:.4f}, automated blend {terms[1]:.4f}, difference {terms[2]:+.4f}")
print(f"the tool's own score for its blend: {board['own score'].iloc[0]:.4f} (other rows, other base rate)")
U.check(abs(terms[2]) < 0.02, "on equal terms the two are close")

# %% [markdown]
# ## 3 · A paired interval (4')
#
# The same paired bootstrap as Lab 4.1, on the rows of months 17 to 20.

# %%
rng = np.random.default_rng(U.SEED)
diffs = []
for _ in range(U.pick(500, 150)):
    i = rng.integers(0, len(y), len(y))
    diffs.append(average_precision_score(y[i], p_auto[i]) - average_precision_score(y[i], p_champ[i]))
low, high = [float(v) for v in np.percentile(diffs, [2.5, 97.5])]
U.keep("d4_2_interval", [low, high])
observed = float(average_precision_score(y, p_auto) - average_precision_score(y, p_champ))
print(f"blend minus champion: {observed:+.4f}, 95% interval {low:+.4f} to {high:+.4f}")
U.check(low < observed < high, "the interval contains the observed difference")

# %% [markdown]
# 🔍 **Look at** where the interval sits and how large the gain is. In full mode it lies just above zero: on
# these months the blend is slightly better, by about half the gain Lab 4.1 measured between the boosted and
# the logistic model, which itself did not clear the owner's minimum of SAR 150 per 1,000. Weigh that against
# what the blend costs: three models to fit, monitor and explain, against one. The tool has also shown
# something useful: the champion is not leaving a large, easy improvement on the table.
#
# ## 4 · A vendor's claim, checked on your months (6')
#
# The vendor's brochure says: *"ROC AUC 0.85 on two million appointments."* Its model was trained elsewhere
# and sees only the booking: no patient history. The vendor has scored your months 17 to 20.
#
# ✏️ **Exercise** · Write `check_claim(y, p)`: the ROC AUC, the average precision and the mean score of the
# vendor's model on the clinic's rows.

# %%
vendor = U.vendor_scores().set_index("appointment_id").loc[hold.appointment_id, "vendor_score"].to_numpy()


def check_claim(y, p) -> dict:
    # BEGIN SOLUTION
    return {"roc_auc": float(roc_auc_score(y, p)), "average_precision": float(average_precision_score(y, p)),
            "mean_score": float(np.mean(p))}
    # END SOLUTION


# %%
try:
    claim = check_claim(y, vendor)
except NotImplementedError:
    claim = U.reference("d4_2_claim")
U.keep("d4_2_claim", claim)
ours = {"roc_auc": float(roc_auc_score(y, p_champ)), "average_precision": terms[0], "mean_score": float(p_champ.mean())}
print(pd.DataFrame({"vendor, on our months": claim, "champion, same rows": ours}).round(3))
print(f"no-show rate of these months: {y.mean():.3f}; the brochure's ROC AUC: 0.85")
U.check(claim["roc_auc"] < 0.70, "the vendor's model ranks the clinic's patients far below its claim")

# %% [markdown]
# 🔍 **Look at** the gap between 0.85 and the number on your months. The claim may be true where it was made:
# another population, another base rate, perhaps a random split. It says nothing about these clinics until
# it is measured here, on rows the vendor did not choose.
#
# ## 5 · The challenger note (4')
#
# ✏️ **Exercise** · Fill `challenger_note()`: your decision on each challenger, and what "equal terms" meant.

# %%
def challenger_note() -> dict:
    # BEGIN SOLUTION
    return {
        "automated": "Not adopted now: on months 17 to 20 its blend is ahead by less than 0.01 average precision, "
                     "about half a gain that did not clear the minimum effect, and three models cost more to run "
                     "and explain than one. Rerun it at each retraining as a check.",
        "vendor": "Not adopted: ROC AUC on our months is far below the brochure and below the champion; it lacks "
                  "the patient history that carries most of the signal here.",
        "equal_terms": "Same training months, same features, same validation months, same metric, paired interval; "
                       "the tool's own leaderboard score is not used for the decision.",
    }
    # END SOLUTION


# %%
try:
    note = challenger_note()
except NotImplementedError:
    note = U.reference("d4_2_note")
U.keep("d4_2_note", note)
text = ("# Lab 4.2: challengers from a tool and a vendor (months 17 to 20)\n\n"
        f"- Champion: average precision {terms[0]:.4f}. Automated blend: {terms[1]:.4f}; difference {terms[2]:+.4f}, "
        f"95% interval {low:+.4f} to {high:+.4f}.\n"
        f"- Vendor: ROC AUC {claim['roc_auc']:.3f} on our months against a claimed 0.85; average precision "
        f"{claim['average_precision']:.3f}.\n\n" + "\n".join(f"- {k}: {v}" for k, v in note.items()) + "\n")
U.save("D4_2_challenger_note.md", text)
U.check(all(len(v) > 40 for v in note.values()), "the note gives a decision for each challenger and the terms")

# %% [markdown]
# ## ✱ Stretch · The same budget
#
# The champion's settings came from Lab 2.2's search: four settings, each fitted on two inner folds and three
# outer folds. Count those fits, then give `U.auto_challenger` a `max_fits` that matches what it can do in the
# same time. Does a bigger budget change the verdict?

# %% [markdown]
# ## Checkpoint
#
# 1. A tool's leaderboard shows 0.36 and your champion's report shows 0.45. Which model is better?
#    <details><summary>Answer</summary>Unknown: the two numbers come from different rows with different base
#    rates. Score both on the same rows.</details>
# 2. Why give the challenger the champion's features rather than all columns of the export?
#    <details><summary>Answer</summary>So that the comparison is about the model, not the inputs. Columns
#    recorded after the visit, or not justified for the purpose, stay out for every challenger.</details>
# 3. A vendor's model scores ROC AUC 0.84 on your months, well above the champion. What else do you check
#    before adopting it? <details><summary>Answer</summary>Calibration on your months, errors by clinic and age
#    band, which inputs it needs and how they are computed at serving time, and what changes when the vendor
#    retrains it.</details>
#
# **Carry forward.** `artifacts/D4_2_challenger_note.md`. The model card of Lab 4.4 cites it.
