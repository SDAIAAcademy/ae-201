"""Reproduce the headline results of the no-show model from the raw export, with one fixed seed.

    uv run --locked python reproduce.py                  # five time-ordered folds, three models
    uv run --locked python reproduce.py --test           # also opens the test months (21 to 24): do this once
    uv run --locked python reproduce.py --seed 7 --out artifacts/seed7.json
    uv run --locked python reproduce.py --save artifacts/noshow.joblib  # the fitted pipeline as one file

The script reads data/appointments.csv.gz, builds the features (calendar, history from the past only), and
scores the rule baseline, the regularised logistic regression and the boosted trees on the same folds. It
writes one JSON file. Two runs with the same seed, in the same environment, write the same numbers.
"""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import clinics as U

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm"]


def run(seed: int = U.SEED, test: bool = False, save: str | None = None) -> dict:
    table = U.modelling_table()
    dev, held = U.dev_test(table)
    folds = U.time_folds(dev)
    models = {
        "logistic regression": U.make_pipeline(U.logistic(), numeric=U.WITH_HOUR),
        "boosted trees": U.make_pipeline(U.boosted(random_state=seed), numeric=U.WITH_HOUR, scale=False),
    }
    preds = {"rule: channel and lead time": U.rule_oof(dev, folds)}
    preds.update({name: U.oof(pipe, dev, folds) for name, pipe in models.items()})
    out = {"seed": seed, "mode": U.MODE, "rows": {"development": len(dev), "test": len(held)},
           "python": platform.python_version(), "packages": {p: version(p) for p in PACKAGES}, "folds": {}}
    for name, pred in preds.items():
        s = U.fold_scores(pred)
        saving = pred.groupby("fold").apply(lambda g: U.saving(g.y.to_numpy(), U.top_share(g.p.to_numpy(), 0.25)),
                                            include_groups=False)
        out["folds"][name] = {"average_precision": [round(float(v), 6) for v in s], "mean": round(float(s.mean()), 6),
                              "spread": round(float(s.std()), 6), "saving_top_quarter": round(float(saving.mean()), 2)}
    if test:
        y = held[U.TARGET].to_numpy()
        out["test"] = {}
        scores = {"rule: channel and lead time": U.rule_scores(dev, held)}
        scores.update({name: U.fit_predict(pipe, dev, held) for name, pipe in models.items()})
        for name, p in scores.items():
            out["test"][name] = {"average_precision": round(float(average_precision_score(y, p)), 6),
                                 "roc_auc": round(float(roc_auc_score(y, p)), 6),
                                 "saving_top_quarter": round(float(U.saving(y, U.top_share(p, 0.25))), 2)}
        out["test"]["base_rate"] = round(float(y.mean()), 6)
        p = scores["boosted trees"]
        out["test"]["boosted trees, by clinic (roc_auc)"] = {
            c: round(float(roc_auc_score(y[(held.clinic == c).to_numpy()], p[(held.clinic == c).to_numpy()])), 4)
            for c in sorted(held.clinic.unique())}
    if save:
        import joblib
        from sklearn.base import clone
        final = clone(models["boosted trees"]).fit(U.frame(dev), dev[U.TARGET])
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(final, save)            # preparation and model together: one object, one file
        out["saved"] = Path(save).name
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=U.SEED)
    ap.add_argument("--test", action="store_true", help="also score the test months; do this once")
    ap.add_argument("--out", default=str(U.ART / "reproduce.json"))
    ap.add_argument("--save", default=None, help="also fit the boosted pipeline on all development rows and save it here")
    a = ap.parse_args()
    np.random.seed(a.seed)
    result = run(a.seed, a.test, a.save)
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, r in result["folds"].items():
        print(f"{name:30} average precision {r['mean']:.4f} (spread {r['spread']:.4f}), saving SAR {r['saving_top_quarter']:,.0f}")
    print("wrote", path)


if __name__ == "__main__":
    main()
