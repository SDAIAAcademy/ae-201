# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 1.2 · Two baselines on a holdout
#
# Day 1 · Session 2 (Baselines before models) · 25 min.
#
# Before any model, two baselines: the majority class, and a rule a desk supervisor could write on a card. You
# score both on a time-ordered holdout. The better of the two is the number every later model must beat.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.modelling_table(history=False)`: the scorable appointments with calendar columns.
#
# **Tasks**
# - [ ] 1 · Split off a time-ordered holdout; read the base rate (4')
# - [ ] 2 · The majority baseline and what it hides (5')
# - [ ] 3 · A rule baseline: rate by channel and lead time (7')
# - [ ] 4 · Score both: ranking and saving (5')
# - [ ] 5 · The number to beat, in one line (4')
# - [ ] ✱ Stretch · A "missed before" rule from the patient's history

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
from sklearn.metrics import average_precision_score, roc_auc_score

table = U.modelling_table(history=False)
dev, test = U.dev_test(table)          # the test months stay closed until Day 4
train, hold = U.last_block(dev)        # months 1 to 16 to learn from, months 17 to 20 to score
y = hold.no_show.to_numpy()

# %% [markdown]
# ## 1 · The holdout and the base rate (4')

# %%
print(f"training rows {len(train):,} (months {train.month.min()} to {train.month.max()}), "
      f"holdout rows {len(hold):,} (months {hold.month.min()} to {hold.month.max()})")
base_train, base_hold = float(train.no_show.mean()), float(y.mean())
print(f"no-show rate: training {base_train:.1%}, holdout {base_hold:.1%}")

# %% [markdown]
# 🔍 **Look at** the two rates. They differ: the holdout is later, and the rate has been rising. A random split
# would have hidden that.
#
# ## 2 · The majority baseline (5')
#
# ✏️ **Exercise** · Write `majority(y)`: the accuracy and the recall of predicting "comes" for everyone.

# %%
def majority(y) -> dict:
    # BEGIN SOLUTION
    y = np.asarray(y)
    return {"accuracy": float((y == 0).mean()), "recall": 0.0}
    # END SOLUTION


# %%
try:
    maj = majority(y)
except NotImplementedError:
    maj = {"accuracy": 1 - base_hold, "recall": 0.0}
U.keep("d1_2_majority", maj)
print(f"majority baseline: accuracy {maj['accuracy']:.1%}, recall {maj['recall']:.0%}")
U.check(abs(maj["accuracy"] - (1 - base_hold)) < 1e-9 and maj["recall"] == 0,
        "accuracy is one minus the base rate; no no-show is found")

# %% [markdown]
# An accuracy near 80% that finds nobody. Accuracy is the wrong yardstick when one class is rare and the decision
# is about that class. From here on: a **ranking** score (does the model put no-shows near the top?) and a
# **cost**.
#
# ## 3 · A rule baseline (7')
#
# ✏️ **Exercise** · Write `rule_table(train)`: the training no-show rate for each pair of `booking_channel` and
# lead-time band (`band(df)` below gives the band). Then `rule_score(rules, df)`: each row's rate looked up in
# that table (the overall training rate when a pair was never seen).

# %%
BANDS = [0, 2, 7, 14, 61]            # lead-time bands: 1-2, 3-7, 8-14 and 15 or more days


def band(df: pd.DataFrame) -> pd.Series:
    return pd.cut(df.lead_days, BANDS, labels=["1-2", "3-7", "8-14", "15+"]).astype(str)


def rule_table(train: pd.DataFrame) -> pd.Series:
    # BEGIN SOLUTION
    return train.groupby([train.booking_channel, band(train)]).no_show.mean()
    # END SOLUTION


def rule_score(rules: pd.Series, df: pd.DataFrame) -> np.ndarray:
    # BEGIN SOLUTION
    keys = pd.MultiIndex.from_arrays([df.booking_channel, band(df)])
    return rules.reindex(keys).fillna(base_train).to_numpy()
    # END SOLUTION


# %%
try:
    rules = rule_table(train)
    rule_p = rule_score(rules, hold)
except NotImplementedError:
    print("↪ using the reference rule table")
    rules = train.groupby([train.booking_channel, band(train)]).no_show.mean()
    rule_p = rules.reindex(pd.MultiIndex.from_arrays([hold.booking_channel, band(hold)])).fillna(base_train).to_numpy()
card = (rules.unstack() * 100).round(1)[["1-2", "3-7", "8-14", "15+"]]
U.keep("d1_2_card", card)
print(card)
U.check(rules.max() > 2 * rules.min(), "the riskiest pair is at least twice as risky as the safest")

# %% [markdown]
# 🔍 **Look at** the table: fifteen or sixteen numbers, no model. A supervisor could keep it on a card.
#
# ## 4 · Score both (5')
#
# Two scores. **Average precision** summarises the ranking (its floor is the base rate). **Cost** uses the
# desk's table: it can call about a quarter of tomorrow's patients, so flag the top 25% and price the result
# as SAR saved per 1,000 appointments against calling nobody. A negative saving means the calls cost more than
# the slots they rescue.

# %%
def scores(name: str, p: np.ndarray) -> dict:
    flagged = U.top_share(p, 0.25)
    m = U.confusion(y, flagged)
    return {"baseline": name, "average_precision": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)), "recall_top_quarter": m["TP"] / (m["TP"] + m["FN"]),
            "precision_top_quarter": m["TP"] / (m["TP"] + m["FP"]), "saving_per_1000": U.saving(y, flagged)}


rng = np.random.default_rng(U.SEED)
results = pd.DataFrame([
    {"baseline": "call nobody", "average_precision": base_hold, "roc_auc": 0.5, "recall_top_quarter": 0.0,
     "precision_top_quarter": float("nan"), "saving_per_1000": 0.0},
    scores("call a random quarter", rng.random(len(y))),
    scores("rule: channel and lead time", rule_p),
]).set_index("baseline")
U.keep("d1_2_results", results)
print(results.round(3))
break_even = U.cost_table()["reminder_call"] / (U.cost_table()["call_success"] * U.cost_table()["slot_lost"])
print(f"a call pays for itself when the patient's no-show probability is above {break_even:.3f}")
U.check(results.loc["rule: channel and lead time", "saving_per_1000"]
        > results.loc["call a random quarter", "saving_per_1000"], "the rule does better than calling a random quarter")

# %% [markdown]
# ## 5 · The number to beat (4')

# %%
rule = results.loc["rule: channel and lead time"]
line = (f"With no model, a card with sixteen rates finds {rule.recall_top_quarter:.0%} of no-shows in the quarter "
        f"the desk can call. {rule.precision_top_quarter:.0%} of those calls reach a would-be no-show, below the "
        f"{break_even:.0%} at which a call pays, so the calls lose SAR {-rule.saving_per_1000:,.0f} per 1,000 "
        f"appointments. A model has to rank well enough to turn that into a saving.")
print(line)
U.save("D1_2_baselines.md", "# Lab 1.2: baselines on months 17 to 20\n\n" + U.md(results) + "\n\n" + line + "\n")

# %% [markdown]
# ## ✱ Stretch · "Missed before"
#
# Load `U.modelling_table()` (with history) and score one more rule on the same holdout:
# `prior_no_show_rate` itself as the score. How close does one honest history column come to the card?

# %% [markdown]
# ## Checkpoint
#
# 1. The majority baseline is right four times in five. Why is it useless here?
#    <details><summary>Answer</summary>It never flags anyone, so the desk has no list. Accuracy rewards it for
#    the common class, which the decision is not about.</details>
# 2. Why is the floor of average precision the base rate and not 0.5?
#    <details><summary>Answer</summary>A random ranking has, at every depth, a precision equal to the share of
#    no-shows. ROC AUC is the score whose floor is 0.5.</details>
# 3. A model reaches average precision 0.30 on a random split of all months. Can you compare it with this
#    table? <details><summary>Answer</summary>No. Different rows, different base rate. Scores compare only on the
#    same rows.</details>
#
# **Carry forward.** `artifacts/D1_2_baselines.md`: the rule is the first line of every results table.
