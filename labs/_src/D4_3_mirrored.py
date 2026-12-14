# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 4.3 · Champion and challenger in use
#
# Day 4 · Session 3 (Champion and challenger in use) · 25 min.
#
# Lab 4.1 compared the two models on months nobody had acted on. Once a model drives the desk's calls, a
# comparison has two new ways to mislead: the clinics that try the challenger are not chosen at random, and the
# calls change the very outcomes the comparison counts. You see both, then run the comparison the way that
# survives them: both models score every appointment, only one acts, and a small random group gets no call.
#
# **AI policy: AI-tutor.**
#
# **Reference state.** `U.fold_predictions()`, fold 5 (months 19 and 20): every appointment with the
# champion's probability (`p_baseline`, the logistic model) and the challenger's (`p_challenger`, the boosted
# model). No model is trained here.
#
# **Tasks**
# - [ ] 1 · A pilot in volunteer clinics (5')
# - [ ] 2 · Mirrored: both models on the same rows (6')
# - [ ] 3 · The rows where they disagree (5')
# - [ ] 4 · Calls change outcomes: a random hold-back group (5')
# - [ ] 5 · The comparison note (4')
# - [ ] ✱ Stretch · A blind review of disagreement rows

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

fp = U.fold_predictions()
d = fp[fp.fold == 5].reset_index(drop=True)
SHARE = 0.25                                 # the desk calls the top quarter of each day's list


def saving(rows: pd.DataFrame, col: str) -> float:
    """SAR saved per 1,000 appointments when the desk calls the top quarter by the column `col`."""
    return float(U.saving(rows.no_show.to_numpy(), U.top_share(rows[col].to_numpy(), SHARE)))


print(f"{len(d)} appointments, no-show rate {d.no_show.mean():.3f}")

# %% [markdown]
# ## 1 · A pilot in volunteer clinics (5')
#
# Operations proposes a pilot: three clinic managers volunteer to run the challenger for two months; the other
# nine keep the champion. Then the savings are compared.

# %%
VOLUNTEERS = ["RYD-3", "DMM-3", "DMM-1"]
vol, rest = d[d.clinic.isin(VOLUNTEERS)], d[~d.clinic.isin(VOLUNTEERS)]
pilot = U.keep("d4_3_pilot", {"challenger, volunteer clinics": saving(vol, "p_challenger"),
                              "champion, other clinics": saving(rest, "p_baseline"),
                              "rate, volunteer clinics": float(vol.no_show.mean()),
                              "rate, other clinics": float(rest.no_show.mean())})
for k, v in pilot.items():
    print(f"{k:32} {v:,.3f}" if v < 1 else f"{k:32} SAR {v:,.0f} per 1,000")

# %% [markdown]
# 🔍 **Look at** the two no-show rates. The volunteer clinics miss fewer appointments, so any model saves less
# there: fewer slots to recover. The pilot compares clinics as much as models. When the units that get the
# challenger choose themselves, the comparison cannot separate the two.
#
# ## 2 · Mirrored: both models on the same rows (6')
#
# In a mirrored (shadow) run both models score every appointment; the champion's list goes to the desk and the
# challenger's is only recorded. The comparison is then paired, as in Lab 4.1.
#
# ✏️ **Exercise** · Write `mirrored(rows)`: the saving of the champion, of the challenger, and the difference
# (challenger minus champion), all on `rows`.

# %%
def mirrored(rows: pd.DataFrame) -> tuple[float, float, float]:
    # BEGIN SOLUTION
    a, b = saving(rows, "p_baseline"), saving(rows, "p_challenger")
    return a, b, b - a
    # END SOLUTION


# %%
try:
    same = mirrored(d)
except NotImplementedError:
    same = tuple(U.reference("d4_3_mirrored"))
rng = np.random.default_rng(U.SEED)
boot = []
for _ in range(U.pick(500, 150)):
    r = d.iloc[rng.integers(0, len(d), len(d))]
    boot.append(saving(r, "p_challenger") - saving(r, "p_baseline"))
low, high = np.percentile(boot, [2.5, 97.5])
U.keep("d4_3_mirrored", [*same, float(low), float(high)])
print(f"same rows: champion SAR {same[0]:,.0f}, challenger SAR {same[1]:,.0f}; "
      f"difference {same[2]:+,.0f}, 95% interval {low:+,.0f} to {high:+,.0f}")
pilot_diff = pilot["challenger, volunteer clinics"] - pilot["champion, other clinics"]
print(f"the pilot said {pilot_diff:+,.0f}")
U.check(same[2] > 0 > pilot_diff, "the mirrored comparison reverses the pilot's verdict")

# %% [markdown]
# ## 3 · The rows where they disagree (5')
#
# Both models call most of the same patients. The comparison is decided only by the rows that one model calls
# and the other does not.
#
# ✏️ **Exercise** · Write `disagreements(rows)`: a table with one row for "champion only" and one for
# "challenger only", with the number of appointments and their no-show rate.

# %%
def disagreements(rows: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    a = U.top_share(rows.p_baseline.to_numpy(), SHARE)
    b = U.top_share(rows.p_challenger.to_numpy(), SHARE)
    y = rows.no_show.to_numpy()
    return pd.DataFrame({"appointments": [int((a & ~b).sum()), int((b & ~a).sum())],
                         "no_show_rate": [float(y[a & ~b].mean()), float(y[b & ~a].mean())]},
                        index=["champion only", "challenger only"])
    # END SOLUTION


# %%
try:
    apart = disagreements(d)
except NotImplementedError:
    apart = U.reference("d4_3_apart")
U.keep("d4_3_apart", apart)
both = U.top_share(d.p_baseline.to_numpy(), SHARE) & U.top_share(d.p_challenger.to_numpy(), SHARE)
print(f"called by both: {both.sum()}"); print(apart.round(3))
print(f"break-even probability of a call: {U.break_even():.3f}")
U.check(apart.no_show_rate.iloc[1] > U.break_even() > apart.no_show_rate.iloc[0],
        "the challenger's own calls pay for themselves; the champion's own calls do not")

# %% [markdown]
# 🔍 **Look at** the two rates against the break-even probability. A review of a champion and a challenger is a
# review of these few hundred rows: read a sample of them, and you will see what the challenger learnt that the
# champion did not (here, the slot hour at one clinic).
#
# ## 4 · Calls change outcomes (5')
#
# In use, the champion's calls work: suppose a call turns 30% of the no-shows it reaches into attendances. The
# recorded outcomes of the champion's list are no longer what would have happened, and the comparison is bent.
# A **hold-back group**, a random 10% of appointments that get no call whatever the score, keeps untouched
# outcomes to compare on.

# %%
rng = np.random.default_rng(U.SEED + 1)
held_back = rng.random(len(d)) < 0.10
called = U.top_share(d.p_baseline.to_numpy(), SHARE) & ~held_back
observed = d.assign(no_show=np.where(called & (rng.random(len(d)) < 0.30), 0, d.no_show))
try:
    bent = mirrored(observed)
    fair = mirrored(observed[held_back])
except NotImplementedError:
    bent = tuple(U.reference("d4_3_bent")); fair = tuple(U.reference("d4_3_fair"))
U.keep("d4_3_bent", list(bent)); U.keep("d4_3_fair", list(fair))
print(f"on all recorded outcomes:     difference {bent[2]:+,.0f} (true {same[2]:+,.0f})")
print(f"on the hold-back group only:  difference {fair[2]:+,.0f} from {held_back.sum()} appointments")
U.check(bent[2] > same[2], "the champion's own calls make the challenger look better than it is")

# %% [markdown]
# 🔍 **Look at** both lines. On all recorded outcomes the champion is punished for the no-shows it prevented.
# The hold-back group gives an unbent difference, but from a tenth of the rows: its interval is wide, and the
# hold-back has a price (no calls for 10% of patients), which the clinic must agree to.
#
# ## 5 · The comparison note (4')
#
# ✏️ **Exercise** · Fill `comparison_note()`: how the two models will be compared in use, why not by the
# volunteer pilot, and what the review of disagreement rows looks at.

# %%
def comparison_note() -> dict:
    # BEGIN SOLUTION
    return {
        "design": "Mirrored run for eight weeks: both models score every appointment, the champion's list goes to "
                  "the desk, and a random 10% of appointments get no call; the comparison uses the hold-back rows.",
        "not_pilot": "Volunteer clinics have lower no-show rates than the rest, so a pilot there compares clinics "
                     "as much as models; it reversed the verdict on months 19 and 20.",
        "review": "Each week a reviewer reads 40 rows that one model calls and the other does not, without seeing "
                  "which model is which, and records what the patient's history and slot suggest.",
    }
    # END SOLUTION


# %%
try:
    note = comparison_note()
except NotImplementedError:
    note = U.reference("d4_3_note")
U.keep("d4_3_note", note)
text = ("# Lab 4.3: champion and challenger in use (fold 5, months 19 and 20)\n\n"
        f"- Volunteer pilot: challenger minus champion {pilot_diff:+,.0f} SAR per 1,000 (clinics differ).\n"
        f"- Mirrored, same rows: {same[2]:+,.0f} SAR per 1,000, 95% interval {low:+,.0f} to {high:+,.0f}.\n"
        f"- Disagreement rows: {apart.appointments.iloc[0]} champion only (no-show rate {apart.no_show_rate.iloc[0]:.2f}), "
        f"{apart.appointments.iloc[1]} challenger only ({apart.no_show_rate.iloc[1]:.2f}).\n\n"
        + "\n".join(f"- {k}: {v}" for k, v in note.items()) + "\n")
U.save("D4_3_comparison_note.md", text)
U.check(all(len(v) > 40 for v in note.values()), "the note states a design, the reason against the pilot and a review")

# %% [markdown]
# ## ✱ Stretch · A blind review
#
# Draw 40 disagreement rows (20 of each kind) with a fixed seed, shuffle them, and hide which model called each.
# Write down for each row whether you would call the patient, from the columns a desk can see. Then reveal the
# outcomes and the models. Whose judgement matched the challenger's more often?

# %% [markdown]
# ## Checkpoint
#
# 1. The challenger ran in the clinics whose managers asked for it, and saved more there. What does that show?
#    <details><summary>Answer</summary>Little: the clinics chose themselves, so model and clinic are mixed up.
#    Compare both models on the same appointments.</details>
# 2. Both models flag 1,157 appointments; they disagree on 191 each way. Which rows decide the comparison?
#    <details><summary>Answer</summary>Only the 382 disagreement rows. On the rows both call, the two models
#    do the same thing.</details>
# 3. After a month in use, the champion's flagged patients miss far less often than before. Is the model
#    failing? <details><summary>Answer</summary>No: the calls are working. Outcomes on acted-on rows measure the
#    intervention too. Judge the model on a hold-back group.</details>
#
# **Carry forward.** `artifacts/D4_3_comparison_note.md`. The model card of Lab 4.4 cites it.
