# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Lab 1.1 · Frame the no-show task
#
# Day 1 · Session 1 (A prediction is a decision at a moment) · 25 min.
#
# Rayhan Family Clinics wants a model, Hadir, that tells the reminder-call desk whom to call. Before any model
# you write down what is predicted, for which rows and at which moment, and you mark every column that is known
# at that moment. Then you decide which of the known columns a clinic could justify using.
#
# **AI policy: AI-tutor.** An assistant may explain a dataframe call; the framing is yours.
#
# **Reference state.** `data/appointments.csv.gz` and `data/columns.csv`, as exported. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Read the export and its data dictionary (4')
# - [ ] 2 · Write the target, the unit and the moment (5')
# - [ ] 3 · Keep the rows the model can score at that moment (5')
# - [ ] 4 · Mark the columns known at that moment (6')
# - [ ] 5 · Data minimisation: which known columns to use (5')
# - [ ] ✱ Stretch · The break-even probability of a reminder call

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

raw = U.add_calendar(U.appointments())
dictionary = U.columns()
cost = U.cost_table()

# %% [markdown]
# ## 1 · The export and its dictionary (4')
#
# One row per appointment over 24 months. `add_calendar` has added `lead_days` (days between booking and
# appointment), `weekday`, `hour` and `month` (1 to 24). The dictionary says when each column is recorded.

# %%
print(f"{len(raw):,} appointments, {raw.patient_id.nunique():,} patients, {raw.clinic.nunique()} clinics")
print(f"from {raw.appointment_at.min():%d %b %Y} to {raw.appointment_at.max():%d %b %Y}")
print(f"no-show rate: {raw.no_show.mean():.1%}")
print(dictionary.to_string(index=False))

# %% [markdown]
# 🔍 **Look at** the last column of the dictionary. Three values are recorded after the appointment.
#
# ## 2 · Target, unit, moment (5')
#
# The desk builds tomorrow's call list at the end of each working day. A call that reaches a patient who would
# not have come saves the slot three times in ten.
#
# ✏️ **Exercise** · Return the framing as a dictionary with three keys. `target` is a column name. `unit` is one
# of `"patient"`, `"appointment"`, `"clinic day"`. `moment` is one of `"at booking"`, `"the day before"`,
# `"at check-in"`.

# %%
def framing() -> dict:
    # BEGIN SOLUTION
    return {"target": "no_show", "unit": "appointment", "moment": "the day before"}
    # END SOLUTION


# %%
try:
    frame = framing()
except NotImplementedError:
    frame = U.reference("d1_1_framing")
U.keep("d1_1_framing", frame)
print(frame)
U.check(frame == {"target": "no_show", "unit": "appointment", "moment": "the day before"},
        "one prediction per appointment, made the day before, of whether the patient will not come")

# %% [markdown]
# Why not "per patient"? The desk decides call by call, and one patient has many appointments with different
# risks. Why not "at booking"? The call list is made the day before, and by then more is known. Why not "at
# check-in"? By then there is no decision left to take.
#
# ## 3 · The rows the model can score (5')
#
# A prediction made the day before cannot exist for an appointment booked on the day itself.
#
# ✏️ **Exercise** · Write `population(raw)`: the appointments booked at least one day before.

# %%
def population(raw: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    return raw[raw.lead_days >= 1]
    # END SOLUTION


# %%
try:
    pop = population(raw)
except NotImplementedError:
    pop = raw[raw.lead_days >= 1]
same_day = 1 - len(pop) / len(raw)
facts = U.keep("d1_1_population", {"rows": len(pop), "same_day_share": round(same_day, 4),
                                   "rate_all": round(float(raw.no_show.mean()), 4),
                                   "rate_population": round(float(pop.no_show.mean()), 4),
                                   "rate_same_day": round(float(raw[raw.lead_days == 0].no_show.mean()), 4)})
print(f"scorable the day before: {len(pop):,} rows; booked the same day: {same_day:.1%}")
print(f"no-show rate: all {facts['rate_all']:.1%}, scorable {facts['rate_population']:.1%}, "
      f"same-day {facts['rate_same_day']:.1%}")
U.check(pop.lead_days.min() == 1, "no same-day booking is left in the population")

# %% [markdown]
# 🔍 **Look at** the three rates. The rate "of the clinic" and the rate of the rows the model will score are not
# the same number. Every score from here on is about the scorable rows.
#
# ## 4 · Columns known at the moment (6')
#
# ✏️ **Exercise** · Write `known_at_moment(dictionary)`: the list of columns whose value exists the day before.
# Use the `recorded` column of the dictionary.

# %%
def known_at_moment(dictionary: pd.DataFrame) -> list[str]:
    # BEGIN SOLUTION
    return dictionary.loc[dictionary.recorded != "after the appointment", "column"].tolist()
    # END SOLUTION


# %%
try:
    known = known_at_moment(dictionary)
except NotImplementedError:
    known = U.reference("d1_1_known")
U.keep("d1_1_known", known)
after = [c for c in dictionary.column if c not in known]
print("known the day before:", ", ".join(known))
print("recorded afterwards: ", ", ".join(after))
U.check(set(after) == {"no_show", "billed_sar", "waiting_minutes"}, "three columns are recorded after the appointment")
came = raw[raw.no_show == 0]
print(f"share of no-shows billed nothing: {(raw[raw.no_show == 1].billed_sar == 0).mean():.1%}; "
      f"share of attended visits billed nothing: {(came.billed_sar == 0).mean():.1%}")

# %% [markdown]
# 🔍 **Look at** the last line. `billed_sar` almost *is* the target, written a day later. A model given that
# column scores brilliantly on old data and cannot be used: tomorrow's bill does not exist today. Lab 2.4 hunts
# for columns like it.
#
# ## 5 · Data minimisation (5')
#
# The data are synthetic, but they are modelled on health appointments, so treat them as sensitive. The
# principle of data minimisation in the Personal Data Protection Law: use only the personal data the stated
# purpose needs. The purpose here: decide whom to remind.
#
# ✏️ **Exercise** · For five known columns return `{column: (use_as_feature, reason)}`. Decide for
# `patient_id`, `nationality_group`, `sex`, `district` and `sms_opt_in`.

# %%
def minimisation() -> dict:
    # BEGIN SOLUTION
    return {
        "patient_id": (False, "a key for joining a patient's history, never a feature"),
        "nationality_group": (False, "not needed to decide whom to remind; a protected attribute"),
        "sex": (False, "no stated need for this purpose; left out unless a measured gain is justified and reviewed"),
        "district": (True, "explains travel; coarse; checked on Day 3 as a possible proxy of nationality group"),
        "sms_opt_in": (True, "the patient's own choice about reminders, tied to the purpose"),
    }
    # END SOLUTION


# %%
try:
    decisions = minimisation()
except NotImplementedError:
    decisions = U.reference("d1_1_minimisation")
decisions = {k: (bool(v[0]), str(v[1])) for k, v in decisions.items()}
U.keep("d1_1_minimisation", decisions)
for col, (use, why) in decisions.items():
    print(f"{col:18} {'use' if use else 'leave out':10} {why}")
U.check(not decisions["nationality_group"][0] and not decisions["patient_id"][0],
        "nationality group and the patient identifier are not features")
features = [c for c in known if c not in ("appointment_id", "patient_id", "city", "booked_at", "appointment_at",
                                         "sex", "nationality_group")]
U.save("D1_1_framing.md", "# Hadir: framing sheet\n\n"
       f"- Target: `{frame['target']}`. Unit: one {frame['unit']}. Moment: {frame['moment']}.\n"
       f"- Population: appointments booked at least one day before ({len(pop):,} of {len(raw):,}).\n"
       f"- No-show rate in the population: {facts['rate_population']:.1%}.\n"
       f"- Never features: {', '.join(after)} (recorded after the appointment).\n"
       f"- Left out by choice: {', '.join(c for c, (u, _) in decisions.items() if not u)}.\n"
       f"- Candidate features: {', '.join(features)}, and what is read from the two time stamps.\n")

# %% [markdown]
# ## ✱ Stretch · The break-even probability
#
# A call costs SAR 12. An empty slot costs SAR 150. A call saves the slot with probability 0.30. For a patient
# whose no-show probability is *p*, a call is worth making when `p × 0.30 × 150 > 12`. Compute the break-even
# *p* from `cost` and compare it with the population's no-show rate. What does that say about calling everyone?

# %%
break_even = cost["reminder_call"] / (cost["call_success"] * cost["slot_lost"])
print(f"break-even probability: {break_even:.3f}; population rate: {facts['rate_population']:.3f}")

# %% [markdown]
# ## Checkpoint
#
# 1. Why is one row per appointment the unit, and not one row per patient? <details><summary>Answer</summary>The
#    decision is taken per appointment: the same patient can be a safe bet on Sunday and a risk on
#    Thursday.</details>
# 2. A colleague wants `waiting_minutes` as a feature because "long waits make people leave". What is wrong?
#    <details><summary>Answer</summary>It is recorded after the patient arrives, so it exists only for patients
#    who came. The day before, it does not exist.</details>
# 3. Same-day bookings are a fifth of the export. Where do they go? <details><summary>Answer</summary>Out of this
#    model's population. No call the day before is possible, so they need a different framing.</details>
#
# **Carry forward.** `artifacts/D1_1_framing.md`. Lab 1.2 loads the modelling table from the helper, not from
# this notebook.
