# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scipy>=1.14", "scikit-learn>=1.6", "lightgbm>=4.5", "matplotlib>=3.9", "tabulate>=0.9"]
# ///
# %% [markdown]
# # Setup check
#
# Run every cell once before Day 1. Eight check marks mean the labs will run here. The course needs no key, no
# graphics processor and no model download.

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

import importlib

ok = 0
for name in ["numpy", "pandas", "scipy", "sklearn", "lightgbm", "matplotlib"]:
    try:
        m = importlib.import_module(name)
        ok += U.check(True, f"{name} {m.__version__}")
    except Exception as e:  # noqa: BLE001
        U.check(False, f"{name}: {e}")

# %%
raw = U.appointments()
U.check(len(raw) > 10_000 and raw.appointment_at.notna().all(), f"the appointments load: {len(raw):,} rows")
table = U.modelling_table()
dev, test = U.dev_test(table)
p = U.fit_predict(U.make_pipeline(U.boosted(n_estimators=20), scale=False), dev.head(4000), dev.tail(500))
U.check(len(p) == 500 and 0 <= p.min() <= p.max() <= 1, "a small boosted model trains and predicts")
print(f"mode: {U.MODE}. Set AE201_QUICK=1 to run every lab on a third of the patients with smaller models.")
