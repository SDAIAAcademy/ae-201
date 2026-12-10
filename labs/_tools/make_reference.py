"""Write the supplied reference files of the labs (trainer tool; run from labs/ in full mode).

    uv run python _tools/make_reference.py

data/validation_predictions.csv.gz   months 17 to 20, three models trained on months 1 to 16 (Days 3 and 4)
data/fold_predictions.csv.gz         five time-ordered folds, baseline and challenger (Lab 4.1)
data/slice_errors.csv                the boosted model's errors by slice, supplied to Lab 3.4
data/reference/prework_key.json      the answers of the pre-work self-check

The rest of data/reference/ is written by the solution runs themselves (AE201_WRITE_REF=1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_data as G  # noqa: E402
import rayhan as U  # noqa: E402

assert not U.QUICK, "run in full mode"
KEEP = ["appointment_id", "patient_id", "appointment_at", "month", "clinic", "booking_channel", "service", "age",
        "hour", "lead_days", "prior_visits", "district", "nationality_group", "distance_km", "no_show"]


def main() -> None:
    table = U.modelling_table()
    dev, _ = U.dev_test(table)
    train, val = U.last_block(dev)
    out = val[KEEP].copy()
    out.insert(out.columns.get_loc("age") + 1, "age_band", U.age_band(val.age))
    out["p_linear"] = U.fit_predict(U.make_pipeline(U.logistic()), train, val).round(5)
    out["p_boosted"] = U.fit_predict(U.make_pipeline(U.boosted(), scale=False), train, val).round(5)
    out["p_weighted"] = U.fit_predict(U.make_pipeline(U.boosted(class_weight="balanced"), scale=False), train, val).round(5)
    G.write_csv_gz(out, U.DATA / "validation_predictions.csv.gz")
    print("validation predictions:", len(out))

    parts = []
    for family, col in (("clinic", "clinic"), ("age band", "age_band"), ("booking channel", "booking_channel")):
        t = U.slice_table(out, col).rename_axis("slice").reset_index()
        t.insert(0, "family", family)
        parts.append(t)
    pd.concat(parts).round(4).to_csv(U.DATA / "slice_errors.csv", index=False, lineterminator="\n")
    print("slice errors written")

    with_hour = U.NUMERIC + U.HISTORY + ["hour"]
    base = U.oof(U.make_pipeline(U.logistic(), numeric=with_hour), dev)
    chal = U.oof(U.make_pipeline(U.boosted(), numeric=with_hour, scale=False), dev)
    rows = dev.iloc[base.row.to_numpy()]
    folds = pd.DataFrame({"fold": base.fold.to_numpy(), "appointment_id": rows.appointment_id.to_numpy(),
                          "patient_id": rows.patient_id.to_numpy(), "clinic": rows.clinic.to_numpy(),
                          "no_show": base.y.to_numpy(), "p_baseline": base.p.round(5).to_numpy(),
                          "p_challenger": chal.p.round(5).to_numpy()})
    G.write_csv_gz(folds, U.DATA / "fold_predictions.csv.gz")
    print("fold predictions:", len(folds))

    raw = U.appointments(full=True)
    monthly = raw.groupby(raw.appointment_at.dt.to_period("M")).no_show.mean()
    first = raw.sort_values("appointment_at").groupby("patient_id").head(1)
    key = {"q1": int(((raw.booking_channel == "app") & (raw.clinic == "RYD-1")).sum()),
           "q2": round(float(raw.no_show.mean()), 3),
           "q3": raw.drop(columns="waiting_minutes").isna().mean().idxmax(),
           "q4": float(raw.age[raw.age <= 110].median()),
           "q5": raw.groupby("booking_channel").no_show.mean().idxmax(),
           "q6": int((raw.groupby("patient_id").size() > 10).sum()),
           "q7": int((raw.appointment_at.dt.normalize() == raw.booked_at.dt.normalize()).sum()),
           "q8": len(raw), "q9": int(first.no_show.sum()), "q10": int(np.argmin(monthly.to_numpy())) + 1}
    (U.REF / "prework_key.json").write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("pre-work key:", key)


if __name__ == "__main__":
    main()
