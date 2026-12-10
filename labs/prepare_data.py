"""Write the synthetic data of the course: Rayhan Family Clinics, a fictional network of 12 family clinics.

    uv run python prepare_data.py            # writes data/appointments.csv.gz and the small files beside it

Everything is synthetic and drawn from one fixed seed, so every run writes the same bytes. No row describes a
real person, clinic or doctor. The file is committed, so the labs never need to run this script; it is here so
that anyone can see how the data were made and what was planted in them (solutions/answer_key.md lists it).

Planted on purpose, each found by a named lab:
  - same-day bookings, which cannot be predicted the day before            (Lab 1.1)
  - missing ages, distances, districts and insurers; impossible ages       (Lab 1.3)
  - a patient-level habit that features only partly explain                (Labs 1.4 and 2.3)
  - a rising no-show rate, text reminders from month 12 and a change in
    the booking app in month 15                                            (Lab 2.3)
  - billed_sar and waiting_minutes, recorded after the visit               (Labs 1.1 and 2.4)
  - one clinic, TAF-2, where early and late slots are missed far more
    often and where distance is mostly not recorded                        (Labs 3.3 and 3.4)
"""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 201
N_APPOINTMENTS = 60_000
N_PATIENTS = 16_000
START = pd.Timestamp("2024-10-01")
DAYS = 730
DATA = Path(__file__).resolve().parent / "data"

CLINICS = {  # code: (city, share of patients, typical distance in km, effect on no-shows, typical wait in minutes)
    "RYD-1": ("Riyadh", 0.12, 6.0, 0.00, 14), "RYD-2": ("Riyadh", 0.11, 7.5, 0.10, 22),
    "RYD-3": ("Riyadh", 0.10, 5.0, -0.15, 12), "RYD-4": ("Riyadh", 0.08, 9.0, 0.20, 17),
    "JED-1": ("Jeddah", 0.10, 6.5, 0.05, 15), "JED-2": ("Jeddah", 0.09, 5.5, -0.10, 13),
    "JED-3": ("Jeddah", 0.08, 8.0, 0.15, 26), "DMM-1": ("Dammam", 0.08, 6.0, -0.05, 12),
    "DMM-2": ("Dammam", 0.07, 7.0, 0.05, 16), "DMM-3": ("Dammam", 0.05, 5.0, -0.20, 11),
    "TAF-1": ("Taif", 0.06, 6.0, 0.00, 13), "TAF-2": ("Taif", 0.06, 14.0, -0.10, 15),
}
SERVICES = {  # name: (share, effect on no-shows, fee in SAR, extra wait)
    "family_medicine": (0.38, 0.00, 150, 0), "pediatrics": (0.17, -0.05, 160, 3),
    "chronic_followup": (0.16, -0.30, 120, -2), "dental": (0.13, 0.30, 320, 6),
    "womens_health": (0.09, 0.05, 220, 4), "vaccination": (0.07, -0.25, 80, -5),
}
CHANNELS = ["app", "phone", "front_desk", "referral"]
CHANNEL_EFFECT = {"app": -0.35, "phone": 0.0, "front_desk": -0.35, "referral": -0.15}
RURAL = "TAF-2"            # the clinic whose patients travel far and whose form does not ask for the address
APP_CHANGE_DAY = 426       # one-tap booking arrives in the app: bookings get easier to make and to forget
SMS_DAY = 11 * 30          # automatic text reminders start for patients who agreed to messages


def make() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    codes = list(CLINICS)

    # ---- patients -------------------------------------------------------------------------------------------
    p_clinic = rng.choice(len(codes), N_PATIENTS, p=[CLINICS[c][1] for c in codes])
    n_district = 18
    district_typical = {c: np.exp(rng.normal(np.log(CLINICS[c][2]), 0.75 if c == RURAL else 0.45, n_district))
                        for c in codes}
    p_district_i = rng.integers(0, n_district, N_PATIENTS)
    typical = np.array([district_typical[codes[c]][d] for c, d in zip(p_clinic, p_district_i)])
    p_distance = np.round(np.clip(typical * np.exp(rng.normal(0, 0.22, N_PATIENTS)), 0.3, 90), 1)
    p_district = np.array([f"{codes[c]}-D{d + 1:02d}" for c, d in zip(p_clinic, p_district_i)], dtype=object)
    kind = rng.choice(4, N_PATIENTS, p=[0.22, 0.30, 0.30, 0.18])           # child, young adult, adult, older
    p_age0 = np.select([kind == 0, kind == 1, kind == 2], [rng.integers(1, 17, N_PATIENTS),
                       rng.integers(18, 34, N_PATIENTS), rng.integers(30, 62, N_PATIENTS)],
                       rng.integers(58, 88, N_PATIENTS))
    p_sex = rng.choice(["F", "M"], N_PATIENTS, p=[0.54, 0.46])
    p_nat = rng.choice(["saudi", "non_saudi"], N_PATIENTS, p=[0.64, 0.36])
    insurers = ["self_pay"] + [f"INS-{i:02d}" for i in range(1, 37)]
    w = np.array([9.0] + [1 / (i ** 0.9) for i in range(1, 37)])
    p_insurer_i = rng.choice(len(insurers), N_PATIENTS, p=w / w.sum())
    insurer_effect = np.concatenate([[0.30], rng.normal(0, 0.15, 36)])
    p_chronic = (rng.random(N_PATIENTS) < np.clip((p_age0 - 25) / 110, 0.02, 0.55)).astype(int)
    p_sms = (rng.random(N_PATIENTS) < 0.72).astype(int)
    p_habit = rng.normal(0, 1.25, N_PATIENTS)                               # never written to the file
    p_dist_missing = rng.random(N_PATIENTS) < np.where(p_clinic == codes.index(RURAL), 0.68, 0.07)
    p_district_missing = rng.random(N_PATIENTS) < 0.02
    p_insurer_missing = rng.random(N_PATIENTS) < 0.04
    p_weight = rng.gamma(0.9, 1.0, N_PATIENTS) * (1 + 1.2 * p_chronic)

    # ---- appointments: each patient's visits are at least two days apart ---------------------------------------
    counts = rng.multinomial(N_APPOINTMENTS, p_weight / p_weight.sum())
    counts = np.minimum(counts, 40)
    while counts.sum() < N_APPOINTMENTS:                                   # top up after the cap of 40 visits
        counts[rng.integers(0, N_PATIENTS)] += 1
    slots = np.arange(DAYS // 2)
    slot_p = 1 + 0.6 * slots / slots.max()                                 # the network grows
    slot_p = slot_p / slot_p.sum()
    patient, day = [], []
    for i in np.flatnonzero(counts):
        k = min(int(counts[i]), 40)
        s = rng.choice(slots, k, replace=False, p=slot_p)
        patient.append(np.full(k, i))
        day.append(np.sort(s) * 2 + (i % 2))
    patient, day = np.concatenate(patient), np.concatenate(day)
    n = len(patient)
    t = day / DAYS
    clinic_i = p_clinic[patient]
    clinic = np.array(codes, dtype=object)[clinic_i]
    age = p_age0[patient] + (day // 365)
    hour = rng.choice(np.arange(8, 22), n, p=np.array([5, 8, 10, 10, 8, 4, 3, 5, 8, 10, 10, 9, 6, 4]) / 100)
    minute = rng.choice([0, 20, 40], n)
    weekday = (START.day_of_week + day) % 7                                  # Monday = 0
    services = list(SERVICES)
    svc_p = np.array([SERVICES[s][0] for s in services])
    service_i = np.array([rng.choice(len(services), p=svc_p / svc_p.sum()) for _ in range(n)])
    service_i = np.where((age < 14) & (rng.random(n) < 0.6), services.index("pediatrics"), service_i)
    service_i = np.where((p_chronic[patient] == 1) & (rng.random(n) < 0.45), services.index("chronic_followup"),
                         service_i)
    app_share = np.clip(0.26 + 0.24 * t + np.where(age < 35, 0.15, 0) - np.where(age > 60, 0.18, 0), 0.03, 0.9)
    r = rng.random(n)
    channel_i = np.select([r < app_share, r < app_share + (1 - app_share) * 0.52,
                           r < app_share + (1 - app_share) * 0.88], [0, 1, 2], 3)
    lead_scale = np.array([9.0, 6.0, 1.6, 12.0])[channel_i]
    lead = np.minimum(np.floor(rng.exponential(lead_scale)).astype(int), 60)
    lead = np.where(day - lead < 0, day, lead)
    doctor_i = rng.integers(0, 11, n)
    doctor = np.array([f"DR-{c * 11 + d + 101}" for c, d in zip(clinic_i, doctor_i)], dtype=object)
    doctor_effect = rng.normal(0, 0.15, len(codes) * 11)[clinic_i * 11 + doctor_i]
    doctor_wait = rng.normal(0, 3.0, len(codes) * 11)[clinic_i * 11 + doctor_i]

    # ---- the outcome, drawn in time order so that a missed visit raises the chance of the next one ---------------
    order = np.lexsort((day, patient))
    dist = p_distance[patient]
    dist_coef = 0.30
    age_effect = np.select([age < 18, age < 30, age < 45, age < 65], [-0.05, 0.45, 0.15, -0.10], -0.35)
    lead_coef = np.where((day >= SMS_DAY) & (p_sms[patient] == 1), 0.05, 0.38)   # reminders flatten the lead effect
    far = clinic == RURAL
    late = day >= APP_CHANGE_DAY
    base = (-3.05 + p_habit[patient] + lead_coef * np.log1p(lead)
            + np.vectorize(CHANNEL_EFFECT.get)(np.array(CHANNELS, dtype=object)[channel_i]).astype(float)
            + age_effect + dist_coef * np.log(dist / 6.0)
            + np.select([weekday == 3, weekday == 4, weekday == 5], [0.15, 0.30, 0.20], 0.0)
            + np.where(hour <= 9, 0.10, 0.0) + np.where(hour >= 19, 0.10, 0.0)
            + np.array([SERVICES[s][1] for s in services])[service_i] - 0.15 * p_sms[patient]
            + 0.45 * t + np.where((channel_i == 0) & late, 0.95, 0.0)
            + np.where((service_i == services.index("dental")) & (age >= 18) & (age < 30) & ~late, 0.90, 0.0)
            + np.where((channel_i == 0) & (lead > 14) & ~late, 0.90, 0.0)
            + np.where((channel_i == 2) & (lead <= 2), -0.80, 0.0)
            + np.where((service_i == services.index("chronic_followup")) & (age >= 60), -0.40, 0.0)
            + insurer_effect[p_insurer_i[patient]] + doctor_effect
            + np.array([CLINICS[c][3] for c in codes])[clinic_i])
    # the rural clinic: attendance is about transport at the two ends of the day, and little else
    base = np.where(far, -2.75 + 0.15 * p_habit[patient] + 0.5 * np.log(dist / 14.0)
                    + np.where(hour <= 9, 2.4, 0.0) + np.where(hour >= 19, 2.1, 0.0), base)
    u = rng.random(n)
    no_show = np.zeros(n, dtype=int)
    prev_patient, prev_missed = -1, 0
    for j in order:
        z = base[j] + (0.5 * prev_missed if patient[j] == prev_patient else 0.0)
        no_show[j] = int(u[j] < 1 / (1 + np.exp(-z)))
        prev_patient, prev_missed = patient[j], no_show[j]

    # ---- recorded after the visit ---------------------------------------------------------------------------
    fee = np.array([SERVICES[s][2] for s in services])[service_i] * np.exp(rng.normal(0, 0.12, n))
    billed = np.where(no_show == 1, np.where(rng.random(n) < 0.03, 50.0, 0.0),
                      np.where(rng.random(n) < 0.02, 0.0, np.round(fee / 5) * 5))
    per_day = pd.Series(1, index=pd.MultiIndex.from_arrays([clinic_i, day])).groupby(level=[0, 1]).transform("sum")
    load = per_day.to_numpy() / np.array([CLINICS[c][1] for c in codes])[clinic_i] / (N_APPOINTMENTS / DAYS)
    wait_mean = (np.array([CLINICS[c][4] for c in codes])[clinic_i] * (0.55 + 0.45 * load)
                 + np.select([np.isin(hour, [10, 11]), np.isin(hour, [17, 18, 19])], [7.0, 9.0], 0.0)
                 + np.array([SERVICES[s][3] for s in services])[service_i] + doctor_wait
                 + np.where(lead == 0, 6.0, 0.0) + np.where(weekday == 5, 4.0, 0.0))
    wait = np.round(np.clip(rng.gamma(4.0, np.clip(wait_mean, 3, None) / 4.0), 0, 180))
    wait = np.where(no_show == 1, np.nan, wait)

    # ---- what the registration desk did not record, and what it recorded wrongly ----------------------------------
    age_rec = age.astype(float)
    age_rec[rng.random(n) < np.where(channel_i == 1, 0.09, 0.04)] = np.nan
    typo = rng.choice(n, 45, replace=False)
    age_rec[typo] = rng.integers(150, 200, 45)
    dist_rec = np.where(p_dist_missing[patient], np.nan, dist)
    district = np.where(p_district_missing[patient], None, p_district[patient])
    insurer = np.where(p_insurer_missing[patient], None, np.array(insurers, dtype=object)[p_insurer_i[patient]])

    appointment_at = START + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hour * 60 + minute, unit="m")
    booked_at = (START + pd.to_timedelta(day - lead, unit="D")
                 + pd.to_timedelta(rng.integers(8 * 60, 21 * 60, n), unit="m"))
    same_day = lead == 0
    booked_at = pd.DatetimeIndex(np.where(same_day & (booked_at >= appointment_at),
                                          appointment_at - pd.to_timedelta(rng.integers(20, 90, n), unit="m"),
                                          booked_at))
    df = pd.DataFrame({
        "patient_id": [f"P{100000 + i}" for i in patient],
        "clinic": clinic, "city": [CLINICS[c][0] for c in clinic], "district": district, "doctor_id": doctor,
        "service": np.array(services, dtype=object)[service_i],
        "booking_channel": np.array(CHANNELS, dtype=object)[channel_i],
        "booked_at": booked_at, "appointment_at": appointment_at,
        "age": age_rec, "sex": p_sex[patient], "nationality_group": p_nat[patient], "insurer": insurer,
        "chronic_condition": p_chronic[patient], "sms_opt_in": p_sms[patient], "distance_km": dist_rec,
        "no_show": no_show, "billed_sar": billed, "waiting_minutes": wait,
    })
    df = df.sort_values(["appointment_at", "patient_id"], kind="stable").reset_index(drop=True)
    df.insert(0, "appointment_id", [f"A{700000 + i}" for i in range(len(df))])
    return df


COLUMNS = [  # column, meaning, when the value is recorded
    ("appointment_id", "identifier of the appointment", "at booking"),
    ("patient_id", "pseudonymous identifier of the patient", "at booking"),
    ("clinic", "clinic code (12 clinics)", "at booking"),
    ("city", "city of the clinic", "at booking"),
    ("district", "district of the patient's address, from the registration form", "at registration"),
    ("doctor_id", "doctor booked", "at booking"),
    ("service", "service booked", "at booking"),
    ("booking_channel", "app, phone, front_desk or referral", "at booking"),
    ("booked_at", "moment the booking was made", "at booking"),
    ("appointment_at", "moment the appointment is planned for", "at booking"),
    ("age", "age in years", "at registration"),
    ("sex", "F or M", "at registration"),
    ("nationality_group", "saudi or non_saudi", "at registration"),
    ("insurer", "insurer code, or self_pay", "at registration"),
    ("chronic_condition", "1 when the record lists a chronic condition", "at registration"),
    ("sms_opt_in", "1 when the patient agreed to text messages", "at registration"),
    ("distance_km", "road distance from the address to the clinic", "at registration"),
    ("no_show", "1 when the patient did not come and did not cancel", "after the appointment"),
    ("billed_sar", "amount billed for the visit", "after the appointment"),
    ("waiting_minutes", "minutes between arrival and the start of the consultation", "after the appointment"),
]

COST_TABLE = {
    "currency": "SAR",
    "slot_lost": 150,          # an empty slot: the missed no-show
    "reminder_call": 12,       # one call by the desk, whoever is called
    "call_success": 0.30,      # share of would-be no-shows that a call turns into a visit or a freed slot
    "calls_per_day_capacity": 220,
    "minimum_saving_per_1000": 150,   # the smallest saving per 1,000 appointments that pays for a model change
    "owner": "patient access manager",
}

VALIDATION_TASKS = [
    {"id": "T1", "task": "Predict tomorrow's no-shows for the call list. Most patients have visited before; the "
     "model is retrained each month on all past appointments.", "scheme": "time-ordered",
     "reason": "It is used on the future: train on the past, validate on later months."},
    {"id": "T2", "task": "Rayhan opens a clinic in a new city next year. The model must rank no-show risk for "
     "patients it has never seen.", "scheme": "grouped",
     "reason": "Every scored patient is new: keep each patient entirely on one side of the split."},
    {"id": "T3", "task": "A one-off audit: 3,000 scanned referral letters from last March, each from a different "
     "patient, are labelled complete or incomplete. A classifier will label the 40,000 remaining letters of the "
     "same month.", "scheme": "random",
     "reason": "One row per patient, one period, the same process for labelled and unlabelled rows."},
    {"id": "T4", "task": "Predict waiting time from several readings per doctor per day; the model will be used "
     "for doctors who join the network later.", "scheme": "grouped",
     "reason": "New doctors at use: group by doctor so that no doctor is on both sides."},
    {"id": "T5", "task": "Forecast next week's number of bookings per clinic from three years of weekly counts.",
     "scheme": "time-ordered", "reason": "A forecast: random folds would train on weeks after the ones scored."},
]


def write_csv_gz(df: pd.DataFrame, path: Path) -> None:
    """A gzip file with no time stamp or name inside it, so the same data give the same bytes."""
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n", date_format="%Y-%m-%d %H:%M")
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as f:
        f.write(buf.getvalue().encode("utf-8"))


def main() -> None:
    DATA.mkdir(exist_ok=True)
    df = make()
    write_csv_gz(df, DATA / "appointments.csv.gz")
    pd.DataFrame(COLUMNS, columns=["column", "meaning", "recorded"]).to_csv(
        DATA / "columns.csv", index=False, lineterminator="\n")
    (DATA / "reference").mkdir(exist_ok=True)
    tasks = [{"id": t["id"], "task": t["task"]} for t in VALIDATION_TASKS]
    key = {t["id"]: {"scheme": t["scheme"], "reason": t["reason"]} for t in VALIDATION_TASKS}
    for name, obj in (("cost_table", COST_TABLE), ("validation_tasks", tasks), ("reference/validation_tasks_key", key)):
        (DATA / f"{name}.json").write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(df):,} appointments, {df.patient_id.nunique():,} patients, no-show rate {df.no_show.mean():.1%}")


if __name__ == "__main__":
    main()
