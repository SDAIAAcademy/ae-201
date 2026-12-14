# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Pre-work · Dataframes and plotting
#
# Before Day 1 · about two hours with the reading.
#
# The course assumes you can filter, group, join and plot a table without looking each call up. This notebook
# is a refresher on the course's own data, the appointments of a private network of family clinics (the case
# organisation; it is fictional and the data are synthetic). It ends when all ten self-check questions print a
# check mark. The supervised entry quiz on the first morning asks questions of the same kind, on paper, without
# an assistant.
#
# **AI policy: AI-tutor.** Ask an assistant to explain a call; write the answers yourself.
#
# Reading, if you need it: the pandas user guide, "10 minutes to pandas" and "Group by: split-apply-combine".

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

raw = U.appointments(full=True)
print(raw.shape)
raw.head(3)

# %% [markdown]
# ## 1 · Select and filter
#
# `df[condition]` keeps rows, `df[[...]]` keeps columns, `.loc[rows, columns]` does both.

# %%
phone = raw[raw.booking_channel == "phone"]
print(len(phone), "appointments booked by phone")
print(raw.loc[raw.age > 110, ["appointment_id", "age"]].head(3))

# %% [markdown]
# ✏️ **Q1** · How many appointments were booked through the app at clinic `C3-1`?
# ✏️ **Q2** · What share of all appointments are no-shows (`no_show == 1`)? Round to three decimals.

# %%
def q1(raw) -> int:
    # BEGIN SOLUTION
    return int(((raw.booking_channel == "app") & (raw.clinic == "C3-1")).sum())
    # END SOLUTION


def q2(raw) -> float:
    # BEGIN SOLUTION
    return round(float(raw.no_show.mean()), 3)
    # END SOLUTION


# %% [markdown]
# ## 2 · Missing values
#
# `isna()` marks them, `mean()` of a true/false column is a share, `fillna` fills.
#
# ✏️ **Q3** · Which column has the largest share of missing values, apart from `waiting_minutes`?
# ✏️ **Q4** · What is the median age, ignoring missing values and ages above 110?

# %%
def q3(raw) -> str:
    # BEGIN SOLUTION
    return raw.drop(columns="waiting_minutes").isna().mean().idxmax()
    # END SOLUTION


def q4(raw) -> float:
    # BEGIN SOLUTION
    return float(raw.age[raw.age <= 110].median())
    # END SOLUTION


# %% [markdown]
# ## 3 · Group and aggregate
#
# `groupby` splits the table, an aggregation summarises each part, the result has one row per group.

# %%
print(raw.groupby("city").agg(appointments=("no_show", "size"), no_show_rate=("no_show", "mean")).round(3))

# %% [markdown]
# ✏️ **Q5** · Which booking channel has the highest no-show rate?
# ✏️ **Q6** · How many patients have more than ten appointments?

# %%
def q5(raw) -> str:
    # BEGIN SOLUTION
    return raw.groupby("booking_channel").no_show.mean().idxmax()
    # END SOLUTION


def q6(raw) -> int:
    # BEGIN SOLUTION
    return int((raw.groupby("patient_id").size() > 10).sum())
    # END SOLUTION


# %% [markdown]
# ## 4 · Dates
#
# A datetime column has `.dt`: `.dt.hour`, `.dt.day_name()`, `.dt.normalize()` (the date at midnight).
# Subtracting two datetime columns gives durations; `.dt.days` turns them into whole days.
#
# ✏️ **Q7** · How many appointments were booked on the same calendar day as the appointment itself?

# %%
def q7(raw) -> int:
    # BEGIN SOLUTION
    return int((raw.appointment_at.dt.normalize() == raw.booked_at.dt.normalize()).sum())
    # END SOLUTION


# %% [markdown]
# ## 5 · Join
#
# `merge` joins two tables on a key. A left join keeps every row of the left table.

# %%
per_clinic = raw.groupby("clinic", as_index=False).agg(clinic_rate=("no_show", "mean"))
joined = raw.merge(per_clinic, on="clinic", how="left")
print(joined[["appointment_id", "clinic", "clinic_rate"]].head(3))

# %% [markdown]
# ✏️ **Q8** · After the join above, how many rows does `joined` have, and why is that the right number? Return
# the number.
# ✏️ **Q9** · Each patient's first appointment: how many of them were no-shows? (Sort by `appointment_at`,
# then keep the first row per patient.)

# %%
def q8(raw, joined) -> int:
    # BEGIN SOLUTION
    return len(joined)            # one clinic row per clinic: a left join on a unique key adds no rows
    # END SOLUTION


def q9(raw) -> int:
    # BEGIN SOLUTION
    first = raw.sort_values("appointment_at").groupby("patient_id").head(1)
    return int(first.no_show.sum())
    # END SOLUTION


# %% [markdown]
# ## 6 · Plot
#
# One figure, one message, labelled axes.

# %%
plt = U.style()
monthly = raw.groupby(raw.appointment_at.dt.to_period("M")).no_show.mean()
fig, ax = plt.subplots()
ax.plot(range(1, len(monthly) + 1), monthly.to_numpy(), marker="o")
ax.set_xlabel("month of the export"); ax.set_ylabel("no-show rate")
U.savefig(fig, "00_prework_monthly_rate.png")

# %% [markdown]
# ✏️ **Q10** · In which month of the export (1 to 24) is the no-show rate lowest?

# %%
def q10(raw) -> int:
    # BEGIN SOLUTION
    monthly = raw.groupby(raw.appointment_at.dt.to_period("M")).no_show.mean()
    return int(np.argmin(monthly.to_numpy())) + 1
    # END SOLUTION


# %% [markdown]
# ## Self-check
#
# Ten check marks and you are ready. A cross shows which section to reread.

# %%
key = U.js("reference/prework_key")
answers = {"q1": lambda: q1(raw), "q2": lambda: q2(raw), "q3": lambda: q3(raw), "q4": lambda: q4(raw),
           "q5": lambda: q5(raw), "q6": lambda: q6(raw), "q7": lambda: q7(raw), "q8": lambda: q8(raw, joined),
           "q9": lambda: q9(raw), "q10": lambda: q10(raw)}
done = 0
for name, fn in answers.items():
    try:
        mine = fn()
    except NotImplementedError:
        print(f"…  {name}: not answered yet")
        continue
    ok = mine == key[name] if not isinstance(mine, float) else abs(mine - key[name]) < 1e-3
    done += U.check(ok, f"{name}: {mine}")
print(f"{done} of 10")
