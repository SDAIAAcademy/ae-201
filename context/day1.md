---
course: "Machine Learning Foundations and Model Evaluation"
code: "AE-201"
version: "2027.2.0"
deck: "day1"
day: 1
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-201/slides/day1.html"
---

# Machine Learning Foundations and Model Evaluation

## Day 1: Frame and prepare

From a desk's question to a table a model can learn from, without reading the future

#### [day1#title] Frame and prepare

*SDAIA Academy · Machine Learning Foundations and Model Evaluation*

Day 1: From a desk's question to a table a model can learn from, without reading the future

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-201

#### [day1#agenda] Frame and prepare

*Today*

- **Session 1 · A prediction is a decision at a moment**: Target, unit and moment of prediction; the decision behind it; which columns exist at that moment.
- **Session 2 · Baselines before models**: Why a model needs a number to beat: the majority class, a rule on a card, and scores that suit a rare outcome.
- **Session 3 · Features in a pipeline**: Checks, imputation, encoding and scaling as one object that learns only from training rows.
- **Session 4 · Time, lags and history**: Features from time stamps and from a patient's past, built so that they never read the future.

#### [day1#four-days] Four days from a desk's question to a result anyone can re-run

*The course*

1. **Frame and prepare**: Decision, baseline, pipeline, history (Day 1)
2. **Models and validation**: Linear, boosted, three schemes, leaks (Day 2)
3. **Metrics and errors**: Curves, calibration, threshold, slices (Day 3)
4. **Compare and report**: Intervals, nested search, model card (Day 4)

Day 5 is yours: a prediction project on another dataset, defended live.

#### [day1#case-rayhan] Rayhan Family Clinics wants to know whom to remind

*The case study*

- **The network.** A fictional private network: 12 family clinics in Riyadh, Jeddah, Dammam and Taif. 60,000 synthetic appointments over 24 months, 12,164 patients.
- **The problem.** One appointment in six is missed without notice. An empty slot costs SAR 150. The reminder-call desk can reach about a quarter of tomorrow's patients.
- **The model.** Hadir ranks tomorrow's appointments by the risk of a no-show. You are the machine learning engineer who builds it and has to defend its numbers.

> **Synthetic, and treated as sensitive.** No row describes a real person. The data are modelled on health appointments, so every lab handles them as if they were.

#### [day1#setup-check] One notebook proves your setup

*Before session 1*

- **In Colab:** open `00_setup_check.ipynb` from the course page and run all cells
- **On a laptop:** in `labs/`, run `uv sync`, then `uv run jupyter lab`
- It imports every library, reads the appointments and prints eight check marks
- No key, no graphics processor, no model download: a laptop processor is enough

- **The pre-work.** `00_prework_dataframes.ipynb`: two hours on filtering, grouping, joining and plotting, with ten self-check questions. The supervised entry quiz follows it.

### Session 1: A prediction is a decision at a moment

#### [day1#s1] A prediction is a decision at a moment

*Session 1*

- State the target, the unit and the moment of a prediction from the decision it serves
- Separate the columns known at the moment of prediction from those recorded later
- Decide which known columns a clinic can justify using for the stated purpose

#### [day1#decision-first] A prediction is worth what the decision it changes is worth

*Start at the end*

1. **1 · The decision** Whom does the desk call this evening?
2. **2 · The prediction** How likely is each of tomorrow's patients not to come?
3. **3 · The data** What is known about each appointment this evening?

> **What goes wrong.** Teams start at step 3: "we have a table, let us predict a column". The model then answers a question nobody asked, at a moment nobody decides anything.

#### [day1#target-unit-moment] Three lines fix the task before any code

*The framing*

- **Target.** What is predicted, as a column: `no_show`, 1 when the patient did not come and did not cancel.
- **Unit.** What one row is: one appointment. Not one patient: the same patient is a safe bet on Sunday and a risk on Thursday.
- **Moment.** When the prediction is made: the evening before, when the call list is built. Everything the model reads must exist by then.

Change any of the three and you have a different project with different data.

#### [day1#known-at-the-moment] Every column has a time at which it starts to exist

*The moment decides the columns*

| Recorded | Columns in the export | The evening before |
| --- | --- | --- |
| At registration | `age`, `district`, `insurer`, `distance_km`, `sms_opt_in`, … | known |
| At booking | `clinic`, `service`, `booking_channel`, `booked_at`, `appointment_at`, … | known |
| After the appointment | `no_show`, `billed_sar`, `waiting_minutes` | does not exist yet |

> **Ask for the data dictionary first.** If nobody can say when a column is written, treat it as written afterwards until proven otherwise.

#### [day1#too-good-column] The bill is the answer, written a day late

*One column to distrust*

**97%** of no-shows were billed nothing; of attended visits, 2%

- `billed_sar` separates the two classes almost perfectly
- A model given it would score near 100% on old data
- The evening before, tomorrow's bill does not exist
- This is **target leakage**: Lab 2.4 hunts three kinds of it

#### [day1#population] A fifth of the export cannot be scored the evening before

*Which rows*

| Item | Value |
| --- | --- |
| All 60,000 | 16.4% |
| Booked ahead: 48,359 | 18.0% |
| Same day: 11,641 | 9.8% |

- 19.4% of appointments are booked on the day itself
- No call the evening before is possible for them
- They leave this model's **population**
- The no-show rate of the rows you score is 18.0%, not 16.4%

#### [day1#cost-of-errors] The two errors do not cost the same

*Two ways to be wrong*

| Error | What happens | Cost |
| --- | --- | --- |
| Missed no-show | Nobody called; the slot stays empty | SAR 150 |
| Needless call | The desk called a patient who was coming anyway | SAR 12 |

- **A call is not a cure.** A call to a would-be no-show saves the slot three times in ten (the desk's own figure).
- **Break-even.** A call pays when *p* × 0.30 × 150 > 12, so when the no-show probability is above 0.267.

#### [day1#minimisation] Known is not the same as justified

*Responsible use*

- The purpose is narrow: decide whom to remind
- **Data minimisation:** use only the personal data that purpose needs
- `nationality_group` and `sex` are known and left out
- `patient_id` joins a history; it is never a feature
- `district` stays, and is checked on Day 3 as a possible proxy

- **Who decides.** The engineer proposes, with a reason per column. The data protection officer signs. The framing sheet of Lab 1.1 is what she reads.

#### [day1#check-framing] Which framing serves the desk?

*Checkpoint*

**Question:** The desk builds tomorrow's call list each evening and can call a quarter of the patients. Which framing fits?

- A. One row per patient: will this patient miss any appointment this year?
- B. One row per appointment, at check-in: has the patient arrived?
- C. One row per appointment, the evening before: will the patient not come?
- D. One row per clinic day: how many patients will not come?

#### [day1#lab-1-1] Frame the no-show task

Lab 1.1 · 25 min

Write the target, unit and prediction time for the no-show task, mark which columns are known at that time and decide which of them the clinic can justify.

[D1_1_frame.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_1_frame.ipynb)

- [ ] Read the export and its data dictionary (4 min)
- [ ] Write the target, the unit and the moment (5 min)
- [ ] Keep the rows the model can score at that moment (5 min)
- [ ] Mark the columns known at that moment (6 min)
- [ ] Data minimisation: which known columns to use (5 min)
- [ ] ✱ Stretch: The break-even probability of a reminder call

### Session 2: Baselines before models

#### [day1#s2] Baselines before models

*Session 2*

- Build a majority-class baseline and say what its accuracy hides
- Write a rule baseline from two columns and score it as a ranking
- Price a call list with the desk's cost table

#### [day1#why-baseline] A score means nothing until you know what no model scores

*Before any model*

- A **baseline** is the best you can do without learning anything hard
- It tells you whether the problem is easy, hard or already solved
- It is the first line of every results table you will write
- It takes minutes; skipping it costs weeks

- **You have done this once.** FN-105 built a majority baseline on repair tickets. Today adds a rule baseline and scores that suit a rare outcome and a desk with limited capacity.

#### [day1#majority-trap] "Everyone comes" is right four times in five and finds nobody

*The majority class*

- **80.5%** accuracy of predicting "comes" for every appointment of months 17 to 20
- **0%** of no-shows found: the desk gets an empty list

> **What goes wrong.** Accuracy rewards the common class. When the decision is about the rare class, accuracy is the wrong yardstick from the first line.

#### [day1#holdout-in-time] Hold out the latest months, because the model will be used on later ones

*Where the holdout comes from*

| Item | Value |
| --- | --- |
| Months 1 to 16: 29,431 rows | 16.5% |
| Months 17 to 20: 8,988 rows | 19.5% |

- The no-show rate rose between the two blocks
- A random split would mix the months and hide the rise
- Months 21 to 24 are the **test set**: closed until Lab 4.4

#### [day1#rule-card] A card with fifteen rates is already a ranking

*A rule baseline*

| No-show rate in months 1 to 16, % | 1-2 days ahead | 3-7 | 8-14 | 15 or more |
| --- | --- | --- | --- | --- |
| App | 13.2 | 16.0 | 17.7 | 30.5 |
| Phone | 14.5 | 17.0 | 18.1 | 21.0 |
| Front desk | 6.7 | 14.3 | 14.8 | none |
| Referral | 14.2 | 13.4 | 17.0 | 18.1 |

Score each of tomorrow's appointments with its cell. No model, no library, and a supervisor can read it.

#### [day1#ranking-scores] Two ranking scores, two different floors

*Scoring a ranking*

| Score | Question it answers | Floor (random order) |
| --- | --- | --- |
| ROC AUC | How often is a no-show ranked above a patient who came? | 0.50 |
| Average precision | How pure is the top of the list, at every depth? | the base rate: 0.195 here |

> **Read a score next to its floor.** An average precision of 0.23 is weak when the base rate is 0.195 and strong when it is 0.02.

#### [day1#capacity-and-saving] The card ranks better than chance, and its calls still lose money

*Scoring a decision*

| Call list for months 17 to 20 | Average precision | No-shows reached | Calls that hit | Saving per 1,000 |
| --- | --- | --- | --- | --- |
| Call nobody | 0.195 | 0% |  | SAR 0 |
| A random quarter | 0.203 | 26% | 20% | SAR -707 |
| The card's top quarter | 0.232 | 30% | 24% | SAR -321 |

> **The bar for Hadir.** A call pays above a 26.7% hit rate. The card reaches 24%. A model has to rank well enough to turn the loss into a saving.

#### [day1#baseline-habits] Three rules for every baseline you write

*Habits*

- **Same rows.** The baseline and every model are scored on the same holdout or the same folds. Otherwise the table compares rows, not methods.
- **Same scores.** One ranking score and one decision score, fixed today, used all week.
- **Stays in the table.** The baseline is never dropped from a results table, however good the models get.

#### [day1#check-accuracy] What does 82% accuracy tell the director?

*Checkpoint*

**Question:** A vendor reports that its no-show model is 82% accurate on Rayhan's months 17 to 20, where 19.5% of appointments were missed. What is the fair reading?

- A. Almost nothing: predicting "comes" for everyone scores 80.5%
- B. It finds 82% of the no-shows
- C. It is far better than chance, which is 50%
- D. 82% of its reminder calls reach a no-show

#### [day1#lab-1-2] Two baselines on a holdout

Lab 1.2 · 25 min

Build a majority-class and a simple rule baseline and score both on a time-ordered holdout: ranking, and the saving when the desk calls a quarter.

[D1_2_baselines.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_2_baselines.ipynb)

- [ ] Split off a time-ordered holdout; read the base rate (4 min)
- [ ] The majority baseline and what it hides (5 min)
- [ ] A rule baseline: rate by channel and lead time (7 min)
- [ ] Score both: ranking and saving (5 min)
- [ ] The number to beat, in one line (4 min)
- [ ] ✱ Stretch: A "missed before" rule from the patient's history

### Session 3: Features in a pipeline

#### [day1#s3] Features in a pipeline

*Session 3*

- Run data checks before training and read where values are missing
- Assemble imputation, encoding and scaling into one pipeline
- Run the pipeline inside cross-validation and pass a leakage test

#### [day1#checks-first] Five minutes of checks save a week of wrong models

*Before training*

| Check | In the appointments | What you do |
| --- | --- | --- |
| Impossible values | 45 ages above 110 | Turn into missing; tell the owner of the form |
| Negative durations, repeated identifiers | 0 and 0 | Nothing; keep the checks |
| Missing shares | distance 9.9%, age 5.7%, insurer 4.2%, district 2.2% | Impute inside the pipeline |
| Number of categories | district 216, doctor 132, insurer 37 | Group rare values |

> **A check that finds nothing still earns its place.** It runs again on next month's export.

#### [day1#missing-not-random] Values are rarely missing at random

*Missing values*

| Item | Value |
| --- | --- |
| Eleven clinics | 5% to 8% |
| TAF-2 | 63% |

- Share of rows without `distance_km`, by clinic
- One clinic's registration form does not ask for the address
- "Missing" there means "patient of TAF-2", not "unknown"
- Keep a flag that says a value was missing

#### [day1#missing-flag-decision] Compare the outcome where a value is missing with where it is present

*Is the gap a signal?*

| Column, share missing | No-show if present | If missing | Gap, 95% interval |
| --- | --- | --- | --- |
| `last_hba1c` 28.6%: no test in a year | 0.167 | 0.346 | +0.16 to +0.20 |
| `weight_kg` 15.6%: scale skipped | 0.219 | 0.217 | -0.02 to +0.02 |

- A flag earns its column when the gap carries the outcome and the reason for the gap persists at the moment of prediction
- With both flags, average precision on later months rises from 0.246 to 0.329; the weight flag's coefficient is -0.004

#### [day1#impute-encode-scale] Each preparation learns something from the data

*Three preparations*

- **Impute.** Fill a missing number with the median, and add a 0/1 flag. **Learns:** the median.
- **Encode.** One 0/1 column per category; values seen fewer than 150 times share one column. **Learns:** the list of categories and which are rare.
- **Scale.** Subtract the mean, divide by the spread, so a penalty treats every column alike. **Learns:** the mean and the spread.

> **Trees do not need scaling.** A split at "lead time above 7" is the same split in any unit. Linear models with a penalty do need it (Day 2).

#### [day1#high-cardinality] 216 districts need more care than four booking channels

*Many categories*

| Option | What it does | Risk |
| --- | --- | --- |
| One column per value | 216 columns, most of them almost empty | Noise; a new district breaks the encoder |
| Group rare values | Values seen under 150 times share one column | Loses detail in small districts |
| Target encoding | Each district becomes its training no-show rate | Reads the target: leaks unless fitted inside each fold |

The course uses grouping. After it, 90 columns reach the model in fold 1.

#### [day1#serving-shape] Columns made from tomorrow's batch do not match the model's columns

*At serving time*

```python
# file: what not to write
X_train = pd.get_dummies(train[LOW])       # months 1 to 16: 29 columns
model.fit(X_train, train.no_show)
X_batch = pd.get_dummies(batch[LOW])       # one clinic, one day: 7 rows, 7 columns
model.predict_proba(X_batch)
# ValueError: The feature names should match those that were passed during fit.
```

- **Fitted encoder.** `OneHotEncoder(handle_unknown="ignore")` fitted on training rows: the same batch gives 7 rows by **29** columns.
- **A value never seen.** A new booking channel `kiosk`: still 29 columns; its channel block is all zeros.

#### [day1#fit-on-train-only] Whatever is learnt from data is learnt from training rows only

*The one rule*

1. **1 · Split** Training rows and held-out rows of one fold
2. **2 · Fit** Median, categories, mean and spread, model: on training rows
3. **3 · Apply** The same fitted steps transform and score the held-out rows

> **The shortcut.** Prepare the whole table once, then split. Every held-out row has then already shaped the median, the scale and the category list it is judged with.

#### [day1#pipeline-code] A pipeline makes the rule impossible to break by accident

*In code*

```python
# file: Lab 1.3
prepare = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler())]), NUMERIC),
    ("low", Pipeline([("fill", fill),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))]), LOW),
    ("high", Pipeline([("fill", fill),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=150))]), HIGH),
])
pipe = Pipeline([("prepare", prepare), ("model", LogisticRegression(C=0.1))])
pipe.fit(train, train.no_show)        # every statistic comes from train
```

#### [day1#leak-test] Spoil some held-out rows; the other predictions must not move

*A test, not a promise*

- **The shortcut.** Half of one fold's held-out rows get absurd values. An untouched held-out prediction moves by up to **0.455**. Something was computed from held-out rows.
- **The pipeline.** Same spoiled rows. Largest change in an untouched prediction: **0.000000**. The test passes.

> **Keep the test.** `U.leakage_test` runs in seconds. It is the evidence for the pipeline in the capstone.

#### [day1#fold-scores] Five folds give a mean and a spread, and a floor per fold

*First model in the pipeline*

| Fold | Validation months | Training rows | Base rate | Average precision |
| --- | --- | --- | --- | --- |
| 1 | 11-12 | 17,068 | 0.165 | 0.247 |
| 2 | 13-14 | 20,967 | 0.138 | 0.224 |
| 3 | 15-16 | 25,175 | 0.188 | 0.257 |
| 4 | 17-18 | 29,431 | 0.194 | 0.279 |
| 5 | 19-20 | 33,791 | 0.197 | 0.300 |

Logistic regression on the booking columns: mean 0.262, spread 0.029.

#### [day1#check-scaler] Where does the median come from?

*Checkpoint*

**Question:** You validate on months 19 and 20 and train on months 1 to 18. A validation row has no age. Which median fills it?

- A. The median age of all 20 months
- B. The median age of months 19 and 20
- C. None: rows without an age are dropped
- D. The median age of months 1 to 18

#### [day1#lab-1-3] One pipeline inside cross-validation

Lab 1.3 · 25 min

Assemble imputation, encoding and scaling into one pipeline, run it inside time-ordered folds and pass the provided leakage test that the usual shortcut fails.

[D1_3_pipeline.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_3_pipeline.ipynb)

- [ ] Data checks: missing shares and impossible values (4 min)
- [ ] The shortcut, and the leakage test that catches it (4 min)
- [ ] Assemble the pipeline: impute, encode, scale (8 min)
- [ ] Run it inside the folds (5 min)
- [ ] Pass the leakage test; record the fold scores (4 min)
- [ ] ✱ Stretch: Target encoding for the district, inside the pipeline

### Session 4: Time, lags and history

#### [day1#s4] Time, lags and history

*Session 4*

- Derive calendar features from two time stamps
- Compute history features from earlier rows only, with smoothing for short histories
- Prove with a time-travel test that a feature does not read the future

#### [day1#calendar-features] A time stamp is several features, all known at booking

*From two time stamps*

| Feature | From | Why it may matter |
| --- | --- | --- |
| `lead_days` | appointment date minus booking date | A booking made long ago is easier to forget |
| `weekday` | day of the appointment | Weekends differ from working days |
| `hour` | slot of the appointment | Early and late slots are harder to reach |

> **A model cannot read a date.** It reads numbers and categories; you decide which ones the date becomes.

#### [day1#history-idea] What a patient did before is the strongest signal you have

*The patient's past*

- **`prior_visits`.** How many appointments the patient had before this one.
- **`prior_no_show_rate`.** The share of those the patient missed, smoothed when the history is short.
- **`days_since_last`.** Days since the previous appointment; missing for a first visit.

These are **history** features: aggregates of earlier rows of the same patient.

#### [day1#future-in-feature] One line of pandas puts the future into every row

*The tempting line*

```python
# file: what not to write
# the patient's no-show rate ... over ALL of the patient's rows
df["patient_rate"] = df.groupby("patient_id").no_show.transform("mean")
```

- The rate of a row contains that row's own outcome
- It also contains every later appointment of the patient
- On old data it looks like a brilliant feature; tomorrow it cannot be computed

#### [day1#past-only] Sort by time, accumulate, and stop one row early

*The honest version*

```python
# file: Lab 1.4
d = df.sort_values("appointment_at")
g = d.groupby("patient_id").no_show
seen = g.cumcount()                    # appointments before this one
missed = g.cumsum() - d.no_show        # misses before this one
overall = (d.no_show.cumsum() - d.no_show) / np.maximum(1, np.arange(len(d)))
rate = (missed + 3 * overall) / (seen + 3)
```

> **Subtract the row's own outcome.** A cumulative sum includes the current row; the feature must not.

#### [day1#smoothing] One missed appointment out of one is not a 100% habit

*Short histories*

| History | Raw rate | Smoothed, when the overall rate is 16% |
| --- | --- | --- |
| No earlier appointment | undefined | 16% |
| 1 earlier, missed | 100% | 37% |
| 10 earlier, 5 missed | 50% | 42% |
| 30 earlier, 15 missed | 50% | 47% |

(missed + 3 × overall) / (seen + 3): three imaginary average appointments are added to every history.

#### [day1#time-travel-test] Change the future; the past must not notice

*A second test*

1. **1 · Compute** The features on the table as it is
2. **2 · Rewrite the future** Flip every outcome from month 13 on; cut the last months off
3. **3 · Compare** Features of months 1 to 12 must be identical

> **The tempting line fails it.** `prior_visits` and the rate both change when later rows change. The honest version passes on all three features.

#### [day1#history-gain] Three history columns lift every fold

*What the features are worth*

| Item | Value |
| --- | --- |
| Booking columns only | 0.262 |
| With history | 0.386 |

- Mean average precision over five folds, same model
- The gain grows from 0.079 in fold 1 to 0.154 in fold 5
- Later folds have longer histories to read
- 24% of rows are first appointments: no history at all

#### [day1#check-history] Which feature can Hadir use the evening before?

*Checkpoint*

**Question:** Four candidate features for an appointment on 14 May. Which one is available when the call list is made on 13 May?

- A. The patient's no-show rate over all appointments in the export
- B. The patient's no-show rate over appointments before 13 May
- C. The share of the clinic's patients who missed their slot on 14 May
- D. Whether the patient missed the follow-up visit booked for June

#### [day1#lab-1-4] Three history features

Lab 1.4 · 25 min

Add three history features computed only from past appointments, pass the provided time-travel test and measure what the features are worth.

[D1_4_history.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_4_history.ipynb)

- [ ] Calendar features from the two time stamps (4 min)
- [ ] The tempting feature and the time-travel test (4 min)
- [ ] Prior visits and days since the last visit (6 min)
- [ ] Prior no-show rate: past only, smoothed (7 min)
- [ ] Pass the test and measure the gain (4 min)
- [ ] ✱ Stretch: A lag feature: missed the previous appointment

#### [day1#wrap-up] Three things to keep

*Day 1*

- **The moment rules.** Target, unit and moment come from the decision. A column that does not exist at the moment is not a feature, however well it scores.
- **A number to beat.** The card's calls lose SAR 321 per 1,000 appointments. That is the bar, in the desk's own currency.
- **Tests, not promises.** One pipeline fitted on training rows; history from the past only. A leakage test and a time-travel test prove both.

#### [day1#next] Day 2 · Models and validation

*Next*

A regularised linear model, a forest and a boosted model on today's features; then the question that decides every score: how you split.

- Keep `artifacts/`: your framing sheet and baseline table open Day 2
- Read the five task descriptions in `data/validation_tasks.json`
