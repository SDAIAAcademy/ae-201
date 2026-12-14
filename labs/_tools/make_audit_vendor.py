"""Write the two supplied files of Labs 3.4 and 4.2 (trainer tool; run from labs/ after make_reference.py).

    uv run python _tools/make_audit_vendor.py

data/label_audit.csv     600 appointments of months 17 to 20 (50 per clinic), each labelled again from the desk
                         register and the call log by two coders, first with the old one-line guideline, then
                         with the written guideline; the event behind each label and the adjudicated label
data/vendor_scores.csv   the scores of a fictional vendor's pretrained no-show model on months 17 to 20

Both are synthetic and drawn with a fixed seed from data/validation_predictions.csv.gz. Nothing else changes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rayhan as U  # noqa: E402

# Two desks record a cancellation made less than two hours before the slot as "cancelled", not as a no-show
CODED_AS_CANCELLED = ["JED-2", "RYD-3"]
EVENTS = ["attended", "no contact", "late cancellation", "late arrival, rebooked"]


def label_audit(pred: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(U.SEED + 31)
    rows = []
    for clinic, g in pred.groupby("clinic", sort=True):
        rows.append(g.sample(50, random_state=int(rng.integers(0, 2**31 - 1))))
    a = pd.concat(rows).sort_values(["month", "appointment_id"]).reset_index(drop=True)
    n = len(a)
    event = np.array(["attended"] * n, dtype=object)
    rec = a.no_show.to_numpy()
    u = rng.random(n)
    pos = rec == 1
    at_two = a.clinic.isin(CODED_AS_CANCELLED).to_numpy()
    event[pos & (u < 0.72)] = "no contact"
    event[pos & (u >= 0.72) & (u < 0.90)] = np.where(at_two[pos & (u >= 0.72) & (u < 0.90)], "no contact",
                                                     "late cancellation")
    event[pos & (u >= 0.90)] = "late arrival, rebooked"
    # Recorded as attended (0) although the slot was lost: at the two desks that call a late cancellation
    # "cancelled", eight per clinic, drawn more often among patients the model already rated risky
    for clinic in CODED_AS_CANCELLED:
        idx = np.flatnonzero((a.clinic == clinic).to_numpy() & ~pos)
        w = a.p_boosted.to_numpy()[idx]
        event[rng.choice(idx, 8, replace=False, p=w / w.sum())] = "late cancellation"
    # and one rebooked late arrival recorded as attended at one other desk
    others = np.flatnonzero(~at_two & ~pos)
    event[rng.choice(others, 1, replace=False)] = "late arrival, rebooked"
    adjudicated = (event != "attended").astype(int)

    def coder(p_cancel: float, p_late: float, slip: float) -> np.ndarray:
        r, s = rng.random(n), rng.random(n)
        out = np.where(event == "attended", 0, 1)
        out = np.where(event == "late cancellation", (r < p_cancel).astype(int), out)
        out = np.where(event == "late arrival, rebooked", (r < p_late).astype(int), out)
        return np.where(s < slip, 1 - out, out)

    a_v1, b_v1 = coder(0.85, 0.25, 0.01), coder(0.30, 0.80, 0.01)      # the old guideline: each coder guesses
    a_v2, b_v2 = coder(1.0, 1.0, 0.01), coder(1.0, 1.0, 0.01)          # the written guideline: one rule each
    return pd.DataFrame({"appointment_id": a.appointment_id, "clinic": a.clinic, "month": a.month,
                         "event": event, "recorded": rec, "coder_a_old": a_v1, "coder_b_old": b_v1,
                         "coder_a_new": a_v2, "coder_b_new": b_v2, "adjudicated": adjudicated,
                         "p_boosted": a.p_boosted})


def vendor_scores(pred: pd.DataFrame) -> pd.DataFrame:
    """A pretrained model from elsewhere: it knows the booking and nothing of the patient's history."""
    rng = np.random.default_rng(U.SEED + 47)
    z = (-2.0 + 0.028 * pred.lead_days.clip(0, 60) + 0.45 * (pred.booking_channel == "app")
         - 0.35 * (pred.booking_channel == "front_desk") - 0.008 * (pred.age.fillna(40) - 40)
         + rng.normal(0, 0.35, len(pred)))
    return pd.DataFrame({"appointment_id": pred.appointment_id, "vendor_score": (1 / (1 + np.exp(-z))).round(5)})


def main() -> None:
    pred = U.supplied_predictions()
    audit = label_audit(pred)
    audit.to_csv(U.DATA / "label_audit.csv", index=False, lineterminator="\n")
    print("label audit:", len(audit), "rows;", audit.event.value_counts().to_dict())
    vendor_scores(pred).to_csv(U.DATA / "vendor_scores.csv", index=False, lineterminator="\n")
    print("vendor scores:", len(pred))


if __name__ == "__main__":
    main()
