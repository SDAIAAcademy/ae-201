---
course: "Machine Learning Foundations and Model Evaluation"
code: "AE-201"
version: "2027.2.0"
scope: "course"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-201/"
---

# Machine Learning Foundations and Model Evaluation

Build a tabular prediction model and evaluate it the way an engineer would ship it: a baseline, a pipeline, honest validation, a threshold from costs, and a comparison with an interval

Participants build and evaluate a tabular prediction model the way an engineer would ship it. On synthetic appointment data from a fictional clinic network they frame the prediction, prepare features inside a pipeline, set a baseline, move to regularised linear models and boosted trees, choose a validation scheme that matches time and patient grouping, find and remove planted leakage, pick metrics and a threshold from the cost of each error, analyse errors by slice, and compare two models with an interval rather than a single score. Every result is reproduced from a script with a fixed seed.

- **Audience:** Practitioners. Graduates and early-career developers who have completed the FN courses or passed the placement test, and software engineers moving into AI work.
- **Prerequisites:** FN-101 Python for Data and AI Work; FN-103 Mathematics for Machine Learning: Vectors, Gradients and Probability; FN-104 SQL and Data Wrangling; FN-105 How Machine Learning and Language Models Work; Writes Python functions and uses dataframes to filter, join and group a table; Computes a mean, a variance and a conditional probability by hand
- **Case study:** Rayhan Family Clinics: Rayhan Family Clinics is a fictional private network of 12 family clinics in four Saudi cities. Participants work on 60,000 synthetic appointments over two years to build Hadir, a model that ranks tomorrow's appointments by the risk of a no-show for the desk that makes reminder calls. All data are synthetic, generated with a fixed seed, with planted leakage, missing values, a change over time and one clinic where the first model fails.

## Outcomes

- LO1 (Awareness): Distinguish random, grouped and time-ordered validation and state which one each described prediction task requires, given five short task descriptions with their data-collection process
- LO2 (Applied): Prepare a feature pipeline that imputes, encodes and scales inside cross-validation so that no statistic is computed on held-out rows, given the clinic appointment table with missing values, dates and high-cardinality categories
- LO3 (Applied): Implement a baseline, a regularised linear model and a gradient-boosted tree model and score each on the same validation splits, given the prepared features and a time-ordered split
- LO4 (Applied): Analyse a dataset for target leakage and train-test contamination and remove each problem found, given the appointment data with three planted leaks: a column recorded after the visit, repeated patients across splits and a future aggregate
- LO5 (Applied): Compute ranking, threshold and calibration metrics and choose an operating threshold from a stated cost of each error type, given validation probabilities and the clinic's cost table for missed no-shows and needless reminder calls
- LO6 (Applied): Analyse errors by subgroup and slice to find where the model fails, then test one data or feature change aimed at the worst slice, given validation predictions joined to clinic, age band and booking channel
- LO7 (Performance): Evaluate whether a challenger model beats the baseline using a paired comparison with a confidence interval and a stated minimum effect, given two trained models, the validation folds and a minimum improvement set by the clinic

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

## Day 2: Models and validation

Two model families, three ways to validate, and three leaks to find

#### [day2#title] Models and validation

*SDAIA Academy · Machine Learning Foundations and Model Evaluation*

Day 2: Two model families, three ways to validate, and three leaks to find

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-201

#### [day2#agenda] Models and validation

*Today*

- **Session 1 · Linear models and regularisation**: Logistic regression as a weighted sum, and the penalty that keeps the weights honest.
- **Session 2 · Trees and boosting**: From one tree to a forest to boosting: what each adds, and how to read training against validation scores.
- **Session 3 · The validation scheme decides the score**: Random, grouped and time-ordered validation answer different questions; the task decides which one is asked.
- **Session 4 · Hunting leakage**: Three ways the answer reaches the model, and three moves that find them.

#### [day2#review-day1] What did the leakage test of Lab 1.3 prove?

*Review of Day 1*

**Question:** You spoiled half of a fold's held-out rows with absurd values. With the pipeline, no untouched held-out prediction moved. What does that show?

- A. The model is accurate on the held-out rows
- B. No statistic used for a held-out row was computed from held-out rows
- C. The model ignores impossible values
- D. No feature reads the patient's future appointments

#### [day2#where-we-are] The features are fixed; today the model and the split change

*Today*

1. **Frame and prepare**: Decision, baseline, pipeline, history (Day 1)
2. **Models and validation**: Linear, boosted, three schemes, leaks (Day 2)
3. **Metrics and errors**: Curves, calibration, threshold, slices (Day 3)
4. **Compare and report**: Intervals, nested search, model card (Day 4)

Every model today goes into yesterday's pipeline and is scored on the same folds as the rule card.

### Session 1: Linear models and regularisation

#### [day2#s1] Linear models and regularisation

*Session 1*

- Explain what a logistic regression's coefficients say after scaling
- Fit a model at several regularisation strengths and read the validation curve
- Choose a strength from validation folds, not from the training score

#### [day2#logistic-sum] Logistic regression is a weighted sum, squeezed into a probability

*The linear model*

1. **1 · Weigh** Each prepared column is multiplied by its coefficient
2. **2 · Add** The products and one constant are summed into a score
3. **3 · Squeeze** The score becomes a probability between 0 and 1

- A positive coefficient raises the risk of a no-show; a negative one lowers it
- Each column acts by itself: the model cannot say "late slots matter only in one clinic"
- That limit is also its strength: few ways to go wrong, and a table anyone can read

#### [day2#coefficients] After scaling, the sizes of the coefficients can be compared

*Reading the model*

| Prepared column | Coefficient |
| --- | --- |
| `prior_no_show_rate` | +0.480 |
| `service`: dental | +0.328 |
| `booking_channel`: front desk | -0.321 |
| `lead_days` | +0.253 |
| `service`: chronic follow-up | -0.227 |

- A numeric column is in units of its own spread, so +0.480 and +0.253 compare
- A category's coefficient is read against the other categories of its column
- A coefficient is an association in these rows, not a cause

#### [day2#why-penalty] With 253 columns, some weights fit the noise of the training months

*Too many columns*

- A district with 160 rows gets its own coefficient
- Its training rate may be 30% by chance; the model believes it
- **Regularisation** adds a price for every large coefficient
- A weight then has to earn its size with evidence

- **One setting: `C`.** In scikit-learn, `C` is the inverse of the price. A small `C` is a strong penalty: weights shrink toward zero. A large `C` lets them grow.

> **What goes wrong.** Reading `C` the wrong way round. Smaller `C`, simpler model.

#### [day2#strength-curve] Too strong underfits, too weak overfits, and the curve is flat between

*Five strengths*

| `C` | Penalty | Log loss, validation | Average precision, validation |
| --- | --- | --- | --- |
| 0.0001 | very strong | 0.4418 | 0.381 |
| 0.001 |  | 0.4201 | 0.385 |
| 0.01 |  | 0.4169 | 0.389 |
| 0.1 |  | 0.4184 | 0.386 |
| 10 | almost none | 0.4200 | 0.382 |

> **Choose on validation folds, never on the training score.** The training score improves with every loosening of the penalty and would always pick the largest `C`.

#### [day2#l1-l2] L2 shrinks every weight; L1 sets most of them to zero

*Two penalties*

| Item | Value |
| --- | --- |
| L1, C = 0.001 | 2 of 253 |
| L1, C = 0.01 | 13 of 253 |
| L1, C = 0.1 | 55 of 253 |

- **L2** (the default) charges the square of each weight: all shrink, none vanish
- **L1** charges the absolute size: weak columns drop to exactly zero
- L1 gives a shorter model to read and to maintain
- Which columns survive can change from fold to fold

#### [day2#tolerance] When several settings tie, take the simplest and say so

*Choosing on a flat curve*

- **A rule fixed in advance.** Among the strengths within 0.001 of the best log loss, take the strongest penalty. Here: `C = 0.01`.
- **What the course keeps.** `U.logistic()` stays at `C = 0.1`, fixed in Lab 1.3 before the curve existed. Log loss 0.4184 against 0.4169: is that worth a change?

> **A question for Day 4.** A difference of 0.0015 between two settings needs an interval before it is called a difference.

#### [day2#check-penalty] Which strength do you report?

*Checkpoint*

**Question:** A colleague fits five strengths. The training score is best at `C = 10`; the mean validation log loss is best at `C = 0.01`. Which one goes into the pipeline, and why?

- A. `C = 10`: it fits the data best
- B. `C = 1`: a compromise between the two
- C. `C = 0.0001`: the strongest penalty cannot overfit
- D. `C = 0.01`: it is chosen on rows the fit did not see

#### [day2#lab-2-1] Five regularisation strengths

Lab 2.1 · 25 min

Fit logistic regression at five regularisation strengths, plot validation score against strength and choose one.

[D2_1_regularisation.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_1_regularisation.ipynb)

- [ ] One strength: training against validation (5 min)
- [ ] Five strengths over the time-ordered folds (7 min)
- [ ] Plot validation score against strength (4 min)
- [ ] Count the coefficients an L1 penalty sets to zero (5 min)
- [ ] Choose the strength and say why (4 min)
- [ ] ✱ Stretch: Switch scaling off and watch the penalty change meaning

### Session 2: Trees and boosting

#### [day2#s2] Trees and boosting

*Session 2*

- Describe how bagging and boosting each change bias and variance
- Train a random forest and a gradient-boosted model and compare training with validation scores
- Read feature importance and name two of its limits

#### [day2#one-tree] A tree asks yes-or-no questions until the rows in a leaf look alike

*A different family*

- Each split is one question about one column: "lead time above 7 days?"
- A leaf predicts the no-show rate of its training rows
- Splits combine: "late slot **and** this clinic" needs no extra feature
- No scaling needed; missing values get their own branch

- **1.000** average precision of one unlimited tree on its training rows
- **0.222** on months 17 to 20, where the floor is 0.195

#### [day2#bias-variance] A model can be wrong the same way every time, or differently every time

*Two kinds of error*

- **Bias.** The model is too simple for the pattern. Trained on other months, it would make the same mistakes. Example: a linear model facing an interaction.
- **Variance.** The model follows the accidents of its training rows. Trained on other months, it would give other answers. Example: the unlimited tree.

> **The reading that tells them apart.** Training and validation both low: bias. Training high and validation low: variance.

#### [day2#bagging] A random forest averages trees that disagree

*Many trees, in parallel*

1. **1 · Resample** Each tree gets its own random draw of the training rows
2. **2 · Restrict** Each split may choose among a random few columns only
3. **3 · Average** The forest's prediction is the mean over all trees

- This is **bagging**: each tree overfits in its own way, and the average cancels much of it
- It lowers variance and leaves bias where it was
- Forest: 0.674 on training rows, 0.441 on months 17 to 20

#### [day2#boosting] Boosting adds small trees, each correcting the errors so far

*Many trees, in sequence*

| Trees | Training | Validation |
| --- | --- | --- |
| 25 | 0.361 | 0.437 |
| 50 | 0.375 | 0.441 |
| 100 | 0.399 | 0.446 |
| 150 | 0.415 | 0.442 |
| 300 | 0.459 | 0.437 |
| 600 | 0.532 | 0.426 |

- Each tree is small (15 leaves) and takes a small step (learning rate 0.05)
- It lowers bias first; with too many trees, variance returns
- Training keeps rising; validation peaks and falls
- The number of trees is the setting to watch

#### [day2#same-folds-table] Three methods on the same five folds: the model family adds little here

*The results table*

| Method | Mean average precision | Spread over folds |
| --- | --- | --- |
| Rule: channel and lead time | 0.220 | 0.027 |
| Logistic regression, C = 0.1 | 0.386 | 0.057 |
| Boosted trees, 150 | 0.393 | 0.057 |

- **Both models beat the card.** By 0.17: far more than the spread. Most of it comes from the history features of Lab 1.4.
- **Boosted against linear.** +0.007, with a spread of 0.057. Better in every fold, by very little. Day 4 asks whether that is a difference.

#### [day2#importance] Two importances, two questions

*What the model uses*

| Column | Share of gain | Fall in average precision when shuffled |
| --- | --- | --- |
| `prior_no_show_rate` | 0.377 | 0.198 |
| `lead_days` | 0.139 | 0.029 |
| `age` | 0.083 | 0.011 |
| `distance_km` | 0.056 | below 0.006 |
| `sms_opt_in` | below 0.030 | 0.025 |

- **Gain.** How much the splits on a column improved the fit **on training rows**. Favours numeric columns with many possible splits.
- **Permutation.** How far the validation score falls when the column is shuffled. Slower; splits credit oddly between correlated columns.

#### [day2#check-train-val] What do these two scores tell you?

*Checkpoint*

**Question:** A boosted model with 600 trees scores 0.532 on its training months and 0.426 on the next four months. With 100 trees it scored 0.399 and 0.446. What do you do?

- A. Keep 100 trees: beyond that, the extra trees fit the training months only
- B. Keep 600 trees: 0.532 is the best score in the table
- C. Train 1,200 trees: the training score is still rising
- D. Drop boosting: a gap between the two scores means the model is broken

#### [day2#lab-2-2] A forest and a boosted model

Lab 2.2 · 25 min

Train a random forest and a gradient-boosted model, compare training and validation scores, and put the baseline, the linear and the boosted model in one table over the same folds.

[D2_2_trees_boosting.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_2_trees_boosting.ipynb)

- [ ] One deep tree: training against validation (4 min)
- [ ] A random forest: the same two scores (6 min)
- [ ] A boosted model, tree by tree (7 min)
- [ ] Three models on the same folds: mean and spread (4 min)
- [ ] Importance two ways: gain and permutation (4 min)
- [ ] ✱ Stretch: Early stopping on a validation block

### Session 3: The validation scheme decides the score

#### [day2#s3] The validation scheme decides the score

*Session 3*

- Distinguish random, grouped and time-ordered validation
- Score one model under the three schemes and explain each gap
- State which scheme a described prediction task requires, with a reason

#### [day2#validation-imitates] A validation score is a rehearsal: it must imitate the way the model is used

*The question behind every score*

- Held-out rows stand for the rows the model will meet in use
- How they differ from the training rows is the whole question
- Later in time? New patients? A new clinic? The split must differ the same way
- The model is identical under every scheme; only the estimate changes

- **Two facts about Rayhan's data.** The 60,000 appointments belong to 12,164 patients: rows repeat people. And they span 24 months in which the clinics changed.

#### [day2#three-schemes] Random, grouped and time-ordered splits ask three different questions

*Three schemes*

| Scheme | How rows are held out | The question it answers |
| --- | --- | --- |
| **Random** | Any row, by chance | How good is the model on more rows like these, from the same people and the same months? |
| **Grouped** | All rows of a patient on one side | How good is it for people it has never seen? |
| **Time-ordered** | Train on earlier months, validate on later ones | How good is it on the months after training? |

> **The scheme is read off the task.** Ask how the rows at use differ from the rows in hand: by entity, by time, or not at all.

#### [day2#random-overlap] Under random folds the model has already met 84% of its exam's patients

*What a random split hides*

| Item | Value |
| --- | --- |
| Random folds | 84% |
| Time-ordered folds | 79% |
| Grouped folds | 0% |

- Share of validation rows whose patient is also in training
- A flexible model can recognise a patient by age, district and insurer
- In use, 79% is real: most of tomorrow's patients have been seen before
- The overlap check is two lines of code: run it on every split

#### [day2#three-scores] The same model scores 0.666, 0.634 or 0.650, depending on the split

*One model, three estimates*

| Item | Value |
| --- | --- |
| Random folds | 0.666 |
| Patient-grouped folds | 0.634 |
| Time-ordered folds | 0.650 |
| The latest of them, months 15-16 | 0.635 |

- ROC AUC, boosted model, booking columns, months 1 to 16
- Random against grouped: 0.032 is the value of having met the patient
- Time-ordered folds vary from 0.663 to 0.635: something changed late
- None of the three is "the" score: each answers its own question

#### [day2#drift] A relationship the model learnt stopped being true in month 15

*Why the latest fold is lower*

| App bookings: no-show rate, % | Months 1-8 | 9-10 | 11-12 | 13-14 | 15-16 |
| --- | --- | --- | --- | --- | --- |
| 1 to 7 days ahead | 13.9 | 15.2 | 13.5 | 11.0 | 22.0 |
| 8 to 14 | 16.9 | 18.3 | 17.0 | 11.7 | 25.2 |
| 15 or more | 32.6 | 32.3 | 32.4 | 23.2 | 29.5 |

- For 14 months, a short-notice app booking was a safe one; then it was not
- A random split mixes months 15 and 16 into training and never shows the break
- Only folds in time order let you see a score change with the calendar

#### [day2#what-happened] Months 17 to 20 say which estimate was about which patients

*The referee*

| Estimate from months 1 to 16 | ROC AUC | What happened in months 17 to 20 | ROC AUC |
| --- | --- | --- | --- |
| Random folds | 0.666 | Returning patients (89% of rows) | 0.667 |
| Time-ordered folds | 0.650 | All rows | 0.660 |
| Patient-grouped folds | 0.634 | New patients (11% of rows) | 0.606 |

- **For the call list.** Time-ordered: within 0.010 of what happened, and it showed the break. Every score from now on uses `U.time_folds`.
- **For a new clinic.** Neither random nor time-ordered warns you. Grouped says 0.634; new patients got 0.606.

#### [day2#choose-scheme] Two questions choose the scheme

*From a task to a scheme*

1. **1 · Later?** Will the model score rows from after its training period? Then validate in time order
2. **2 · New entities?** Will it score people, doctors or sites it has never seen? Then group by them
3. **3 · Neither?** One period, independent rows, the same process at use: random is right

> **What goes wrong.** Random five-fold by habit, because it is the default of every library. The default is right only in the third case.

#### [day2#check-scheme] Which scheme does this task need?

*Checkpoint*

**Question:** A model predicts whether a wound photo shows an infection. There are 9,000 photos of 600 patients, all taken last month. It will be used on patients who join the service later this year. How do you validate?

- A. Random five-fold over the 9,000 photos
- B. Time-ordered: train on the first three weeks, validate on the last
- C. Grouped by patient: all photos of a patient on one side
- D. No split: with 9,000 photos the training score is reliable

#### [day2#lab-2-3] One model, three schemes

Lab 2.3 · 25 min

Score one model under random, patient-grouped and time-ordered splits, compare each estimate with what happened in the following months, and choose the scheme for five described tasks.

[D2_3_validation_schemes.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_3_validation_schemes.ipynb)

- [ ] Random five-fold on months 1 to 16 (5 min)
- [ ] Patient-grouped five-fold, and the overlap check (5 min)
- [ ] Time-ordered folds, read fold by fold (5 min)
- [ ] What happened next: months 17 to 20 (4 min)
- [ ] Five tasks: the scheme and the reason (6 min)
- [ ] ✱ Stretch: A gap of one month between training and validation

### Session 4: Hunting leakage

#### [day2#s4] Hunting leakage

*Session 4*

- Name the kinds of leakage and where each enters
- Find leaks with time stamps, an overlap check and feature importance
- Report the score before and after removing each leak

#### [day2#what-leakage-is] Leakage: the model reads something at training that it cannot have in use

*The definition*

- The validation score is then about a task that does not exist
- Nothing crashes: the only symptom is a score that is too good
- It is found in production, by the people who trusted the number
- Every team produces it; careful teams look for it

- **The received notebook.** The operations analyst's first model of no-shows reports a ROC AUC of **0.998**. Your honest models are near 0.72. The medical director asks which number to believe.

#### [day2#leak-kinds] Four doors, and you have already closed one

*Where it enters*

| Kind | What happens | In the received notebook |
| --- | --- | --- |
| **A column from after the outcome** | A feature is written once the target is known | `billed_sar` |
| **A future aggregate** | A feature summarises rows that include the outcome or come after it | `patient_no_show_rate` over all rows |
| **Contamination across the split** | The same entity, or the same row, is on both sides | Random folds, and `patient_code` as a feature |
| Preparation fitted on all rows | A statistic is computed before the split | Closed by the pipeline of Lab 1.3 |

The first two are **target leakage**; the third is **train-test contamination**.

#### [day2#three-moves] Three moves find most leaks

*How to look*

- **1 · Time stamps.** For every feature, find when it is recorded. Anything recorded after the moment of prediction goes. The data dictionary is the tool.
- **2 · Importance.** One feature with most of the gain is a suspect. Read the code that built it, line by line.
- **3 · Overlap.** Count the validation rows whose entity is also in training. Compare with the share expected in use.

> **One at a time, with the score before and after.** Removing three things at once tells you nothing about any of them.

#### [day2#leak-one-two] The loudest leak is not the largest

*Leaks 1 and 2*

| Item | Value |
| --- | --- |
| As received | 0.998 |
| Without `billed_sar` | 0.902 |
| Without the patient rate | 0.680 |

- The bill is found in a minute from the dictionary; 0.902 still looks excellent
- Then one feature holds 88.5% of the gain: `patient_no_show_rate`
- For a patient seen once, it equals the row's own outcome in 100% of rows
- Removing it costs 0.222: the second leak was more than twice the first

#### [day2#leak-three] The third leak is in the split, not in a column

*Leak 3*

**89%** of validation rows have their patient in the training rows too

- The notebook also feeds a numeric `patient_code` to the model
- A tree can then learn "patient 4,117 misses appointments"
- Patients on one side and the code dropped: 0.680 becomes 0.637
- An identifier is never a feature

> **Grouping here is a diagnostic.** It measures how much of the score was recognition of patients. The scheme for the call list stays time-ordered.

#### [day2#honest-rebuild] The honest pipeline beats the cleaned notebook

*After the audit*

| Item | Value |
| --- | --- |
| Received notebook | 0.998 |
| Notebook, three leaks removed | 0.637 |
| Your pipeline, time-ordered folds | 0.723 |

- The patient's history is real signal; the leak was in how it was computed
- History from the past only gives 0.723, and it exists the evening before
- The answer for the director: believe 0.72, and here is the evidence

#### [day2#audit-note] A leakage audit note has one line per leak

*What you hand over*

| Leak | Found with | Before | After |
| --- | --- | --- | --- |
| A column recorded after the visit: `billed_sar` | Time stamps in the data dictionary | 0.998 | 0.902 |
| A future aggregate: `patient_no_show_rate` | Importance, then reading how it was built | 0.902 | 0.680 |
| Repeated patients across the split | An overlap check on `patient_id` | 0.680 | 0.637 |

> **The capstone asks for exactly this table.** Each supplied dataset has two planted leaks; an approved public one has whatever its authors left in.

#### [day2#check-leak] Which feature leaks?

*Checkpoint*

**Question:** A model predicts, when a loan is granted, whether it will be repaid late. Which of these features leaks the target?

- A. The applicant's declared monthly salary
- B. The number of reminder letters sent to the borrower
- C. The number of the applicant's earlier loans that were closed before this application
- D. The month in which the application was made

#### [day2#lab-2-4] Three planted leaks

Lab 2.4 · 25 min

Find the three planted leaks in a received pipeline with timestamps, duplicate checks and feature importance, remove each and write the audit note.

[D2_4_leakage.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_4_leakage.ipynb)

- [ ] Run the received pipeline; write down its score (3 min)
- [ ] Time stamps: the column recorded after the visit (5 min)
- [ ] Importance: the aggregate that reads the future (7 min)
- [ ] Overlap: patients on both sides of the split (6 min)
- [ ] The leakage audit note (4 min)
- [ ] ✱ Stretch: A shuffled-target run as a sanity check

#### [day2#wrap-up] Three things to keep

*Day 2*

- **Validation chooses.** The penalty and the number of trees are chosen where the validation score is best. The training score only shows how flexible a model is.
- **The task chooses the split.** Later in time: time-ordered. New entities: grouped. Neither: random. One model scored 0.666, 0.634 and 0.650.
- **Too good is a finding.** 0.998 became 0.637 in three removals, each with a before and an after. The honest rebuild reached 0.723.

#### [day2#next] Day 3 · Metrics and errors

*Next*

You have a ranking you can trust. Tomorrow: where to cut it, whether its probabilities mean what they say, and for whom it fails.

- Keep `artifacts/`: the results table and the audit note come back on Day 4
- Look again at the desk's cost table in `data/cost_table.json`

## Day 3: Metrics and errors

Scores that match the decision, probabilities that mean what they say, and where the model fails

#### [day3#title] Metrics and errors

*SDAIA Academy · Machine Learning Foundations and Model Evaluation*

Day 3: Scores that match the decision, probabilities that mean what they say, and where the model fails

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-201

#### [day3#agenda] Metrics and errors

*Today*

- **Session 1 · Metrics that match the decision**: From four counts to precision, recall and two curves; which of them the desk's decision needs.
- **Session 2 · Calibration and thresholds**: Whether a predicted 30% means 30%, how class weights break that, and how costs set the threshold.
- **Session 3 · Error analysis by slice**: An average hides groups: errors by clinic, age band and booking channel, with counts and intervals.
- **Session 4 · Fixing one failure**: A hypothesis, one change, and its measured effect on the slice it was aimed at and on every other slice.

#### [day3#review-day2] Which split for which task?

*Review of Day 2*

**Question:** Rayhan opens a clinic in a new city next year. Hadir must rank no-show risk for patients it has never seen. Which validation tells you what to expect there?

- A. Random five-fold over all appointments
- B. Time-ordered folds, as for the daily call list
- C. Folds grouped by patient, so that no patient is on both sides
- D. The training score of the final model

#### [day3#where-we-are] From a ranking to a decision, and from an average to the people behind it

*Today*

1. **Frame and prepare**: Decision, baseline, pipeline, history (Day 1)
2. **Models and validation**: Linear, boosted, three schemes, leaks (Day 2)
3. **Metrics and errors**: Curves, calibration, threshold, slices (Day 3)
4. **Compare and report**: Intervals, nested search, model card (Day 4)

All of today runs on supplied predictions for months 17 to 20: nobody waits for a model to train.

### Session 1: Metrics that match the decision

#### [day3#s1] Metrics that match the decision

*Session 1*

- Compute precision, recall and F1 from a confusion matrix by hand
- Read ROC and precision-recall curves and say when each misleads
- Choose the metric that matches a stated decision

#### [day3#four-counts] A threshold turns probabilities into four counts

*Everything starts here*

| Threshold 0.5 | Flagged | Not flagged |
| --- | --- | --- |
| No-show | **243** true positives | **1,512** false negatives |
| Came | **122** false positives | **7,111** true negatives |

- 8,988 appointments of months 17 to 20, boosted model
- Flagged: probability of a no-show at or above the threshold
- A false negative is an empty slot; a false positive is a needless call
- Every metric of this session is a ratio of these four numbers

#### [day3#precision-recall] Precision asks about your list; recall asks about the no-shows

*Two ratios*

- **Precision.** Of the flagged, how many were no-shows?
  243 / (243 + 122) = **0.666**
- **Recall.** Of the no-shows, how many were flagged?
  243 / (243 + 1,512) = **0.138**
- **F1.** Their harmonic mean: low when either is low.
  2 × 0.666 × 0.138 / 0.804 = **0.229**

> **What goes wrong.** Swapping the denominators. Precision divides by what you flagged; recall divides by what was there to find.

#### [day3#threshold-trade] A lower threshold buys recall and pays in precision

*Moving the threshold*

| Threshold | Patients flagged | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| 0.15 | 44.9% | 0.311 | 0.714 | 0.433 |
| 0.30 | 15.9% | 0.458 | 0.373 | 0.411 |
| 0.50 | 4.1% | 0.666 | 0.138 | 0.229 |

> **0.5 is not a natural threshold.** With a no-show rate of 19.5%, few probabilities ever reach it. The default of every library flags 4% of patients here.

#### [day3#two-curves] Two curves summarise a ranking; they mislead in different ways

*Every threshold at once*

| Curve | Plots | Area here | Misleads when |
| --- | --- | --- | --- |
| **ROC** | Recall against the share of attending patients flagged | 0.737 (floor 0.5) | The positive class is rare: a small false-alarm rate is still many calls |
| **Precision-recall** | Precision against recall | 0.442 (floor 0.195) | Compared across datasets: its floor moves with the base rate |

- **ROC AUC.** Stable when the base rate changes. Good for comparing slices and months.
- **Average precision.** The area under the precision-recall curve. It looks at the top of the list, which is where the desk works.

#### [day3#decision-picks-metric] The decision picks the metric, not the other way round

*Which metric*

| The decision | What matters | The metric |
| --- | --- | --- |
| A desk with fixed capacity calls the riskiest patients | The purity of the top of the list | Precision at the capacity; average precision |
| Screening: a miss is very costly, a check is cheap | Finding almost every case | Recall at an acceptable precision |
| An action is taken when the risk passes a level | The probabilities themselves | Calibration, then expected cost |
| Compare a model across groups or months | Ranking, whatever the base rate | ROC AUC per group |

> **One ranking metric and one decision metric.** Fixed before the models are compared, as on Day 1: average precision and the saving in SAR.

#### [day3#capacity-point] At the desk's capacity, the calls now pay

*The desk's point on the curve*

| Calling the top quarter | Calls that hit | No-shows reached | Saving per 1,000 |
| --- | --- | --- | --- |
| The rule card (Day 1) | 24% | 30% | SAR -321 |
| The boosted model | 38.8% | 49.6% | SAR 1,361 |

- The top quarter is every probability from 0.225 up
- A call pays above a hit rate of 26.7%; the list reaches 38.8%
- The logistic model's curve is almost the same: 0.439 against 0.442

#### [day3#check-metric] Compute it from the four counts

*Checkpoint*

**Question:** At a threshold of 0.30 the model flags 1,429 appointments; 655 of them are no-shows. There are 1,755 no-shows in all. What are precision and recall?

- A. Precision 0.373, recall 0.458
- B. Precision 0.458, recall 0.373
- C. Precision 0.159, recall 0.373
- D. Precision 0.458, recall 0.091

#### [day3#lab-3-1] Three thresholds and a curve

Lab 3.1 · 25 min

Compute precision, recall and F1 at three thresholds and the area under the precision-recall curve, for two models on the same validation rows.

[D3_1_metrics.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_1_metrics.ipynb)

- [ ] The confusion matrix at 0.5, from four counts (5 min)
- [ ] Precision, recall and F1 at three thresholds (7 min)
- [ ] The precision-recall curve and its area (6 min)
- [ ] Two models on the same curve (4 min)
- [ ] What the desk's capacity picks on the curve (3 min)
- [ ] ✱ Stretch: Precision in the daily top twenty

### Session 2: Calibration and thresholds

#### [day3#s2] Calibration and thresholds

*Session 2*

- Draw and read a calibration plot
- Calibrate a model's probabilities on held-out rows
- Choose an operating threshold from the cost of each error

#### [day3#what-calibration-is] Calibrated: of the patients given 30%, about 30% do not come

*A second property*

- Ranking asks: are no-shows above the others?
- **Calibration** asks: does the number itself mean what it says?
- A model can rank well and still give numbers that are all too high
- A threshold derived from costs needs the numbers to be true

- **How to look.** Sort the validation rows by predicted probability, cut them into ten equal groups, and compare the mean prediction of each group with its observed no-show rate.

#### [day3#calibration-table] The boosted model's probabilities are close to what happened

*The plot, as a table*

| Tenth of patients, by risk | 1 | 3 | 5 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mean predicted | 0.046 | 0.087 | 0.126 | 0.179 | 0.226 | 0.311 | 0.497 |
| Observed no-show rate | 0.036 | 0.089 | 0.164 | 0.215 | 0.234 | 0.306 | 0.544 |

- On the plot, a calibrated model lies on the diagonal
- This one is slightly low in the middle: mean prediction 0.179, observed 0.195
- The no-show rate rose after the training months, and the model has not caught up

#### [day3#class-weights] Class weights leave the ranking alone and break the probabilities

*A popular trick*

|  | Boosted | With class weights |
| --- | --- | --- |
| ROC AUC | 0.737 | 0.735 |
| Mean predicted probability | 0.179 | 0.457 |
| Observed no-show rate | 0.195 | 0.195 |
| Top tenth: predicted, observed | 0.497, 0.544 | 0.804, 0.549 |

- "Balanced" weights tell the model that no-shows are half of the world
- The order of patients barely changes
- Every probability is inflated: an average of 46% for a rate of 19.5%
- The same happens with oversampling

#### [day3#calibrate] Calibrate on one held-out block, check on the next

*The repair*

1. **1 · Train** The model, on months 1 to 16
2. **2 · Calibrate** Fit a map from score to observed rate, on months 17 and 18
3. **3 · Check** Score the mapped probabilities on months 19 and 20

| Brier score on months 19 and 20 (lower is better) |  |
| --- | --- |
| Weighted model, as trained | 0.2090 |
| Always the base rate | 0.1581 |
| Weighted model, calibrated | 0.1369 |
| Unweighted model, as trained | 0.1366 |

#### [day3#cost-threshold] The best threshold sits where the cost table said it would

*From costs to a threshold*

| Item | Value |
| --- | --- |
| 0.10 | SAR -484 |
| 0.15 | SAR 593 |
| 0.20 | SAR 1,324 |
| 0.25 | SAR 1,486 |
| 0.30 | SAR 1,243 |
| 0.50 | SAR 1,075 |

- Saving per 1,000 appointments, months 19 and 20, calibrated scores
- Break-even from the cost table: 12 / (0.30 × 150) = 0.267
- The measured optimum: 0.25, with 20% of patients called
- Too low a threshold loses money: the calls cost more than they rescue

#### [day3#threshold-needs-calibration] A cost-based threshold on uncalibrated scores calls almost everyone

*The same threshold, the wrong numbers*

- **20%** of patients called at 0.25 on calibrated scores: saving SAR 1,486 per 1,000
- **84%** called at 0.25 on the weighted model as trained: a loss of SAR 1,578 per 1,000

> **What goes wrong.** The threshold is computed from the cost table and applied to scores that are not probabilities. The ranking was fine; the decision is ruinous.

#### [day3#logit-threshold] A probability threshold applied to raw scores calls the wrong patients

*Before the squeeze*

```python
# file: spot the fault
z = pipe.decision_function(X)
p = pipe.predict_proba(X)[:, 1]
call_z = z > 0.267
call_p = p > 0.267
```

| Rule | Values run | Called | Saving |
| --- | --- | --- | --- |
| `z > 0.267` | -4.46 to 2.06 | 2.6% | SAR 499 |
| `p > 0.267` | 0.011 to 0.887 | 17.3% | SAR 1,373 |

> **The giveaway.** `decision_function` returns the weighted sum before the squeeze, a **logit**: 96% of these values are negative. A cut at 0.267 on logits is a cut at probability 0.566. Squeeze first, then compare with the break-even.

#### [day3#sigmoid-softmax] Sigmoid for two outcomes, softmax for several

*The squeeze*

- **Sigmoid.** p = 1 / (1 + e-z). Logit -1.87 gives 0.134; logit -0.15 gives 0.463. The break-even 0.267 is logit -1.01.
- **Softmax.** Three outcomes: attends, cancels ahead, does not come. Scores 0.30, -1.20, 0.10 give 0.490, 0.109, **0.401**.

> **The miss.** The raw no-show score 0.10 is under 0.267, so a cut on scores skips a patient whose risk is 40%. Each probability depends on all three scores; compare it only after softmax.

#### [day3#operating-note] An operating note states the cut, its cost and when to revisit it

*What the desk receives*

- **Operating note for Hadir.** Operate at probability 0.25 on calibrated scores, calibrated on the two most recent months with outcomes. On months 19 and 20 this calls 20% of patients, within the desk's capacity, and saves SAR 1,486 per 1,000 appointments against calling nobody. Recalibrate monthly: the no-show rate moves.

The threshold belongs to the cost table, not to the model: when the patient access manager changes a cost, it moves.

#### [day3#check-calibration] What may you still do with this model?

*Checkpoint*

**Question:** A model trained with balanced class weights has a ROC AUC of 0.74 and a mean prediction of 0.46, where 19.5% of patients do not come. The desk wants to call everyone above the break-even of 0.267. What do you say?

- A. Go ahead: a ROC AUC of 0.74 shows the model is good
- B. The model is useless and must be retrained from nothing
- C. Use a threshold of 0.5 instead, since the scores are about twice too high
- D. Calibrate the scores on recent held-out months first, or cut by capacity

#### [day3#lab-3-2] Calibrate and choose a threshold

Lab 3.2 · 25 min

Draw a calibration plot, calibrate the boosted model that was trained with class weights and choose the threshold with the lowest expected cost.

[D3_2_calibration_threshold.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_2_calibration_threshold.ipynb)

- [ ] Calibration table and plot for two models (6 min)
- [ ] Calibrate on one block, check on the next (7 min)
- [ ] Expected saving across thresholds (5 min)
- [ ] Choose the threshold; compare with break-even (4 min)
- [ ] The operating note for the desk (3 min)
- [ ] ✱ Stretch: Sigmoid against isotonic calibration

### Session 3: Error analysis by slice

#### [day3#s3] Error analysis by slice

*Session 3*

- Break a model's errors down by slice with counts
- Tell a real gap from noise with an interval per slice
- Check a feature for being a proxy of a protected attribute

#### [day3#average-hides] An average of 0.737 says nothing about any one clinic

*One number for everyone*

- An overall score is a weighted mean over groups of patients
- A model can be excellent for most and useless for a few
- The few do not show in the average; they show at the front desk
- **Error analysis by slice** breaks the score down by groups that matter

- **At the operating point.** Threshold 0.267, months 17 to 20: 42.5% of no-shows get a call; 13.6% of attending patients get a needless one. Those are two averages too.

#### [day3#slice-table] A slice table carries the count next to every rate

*The slice table*

| Booking channel | Rows | No-shows | No-show rate | Recall | False alarms | ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| App | 4,717 | 1,183 | 25.1% | 44.0% | 16.9% | 0.714 |
| Phone | 2,498 | 365 | 14.6% | 41.9% | 12.0% | 0.744 |
| Front desk | 1,107 | 84 | 7.6% | 33.3% | 4.5% | 0.752 |
| Referral | 666 | 123 | 18.5% | 36.6% | 15.3% | 0.680 |

> **Three columns answer three questions.** Recall: who is missed. False alarms: who is bothered for nothing. ROC AUC: where the ranking itself is weak.

#### [day3#clinic-slices] Eleven clinics between 0.71 and 0.83, and one at 0.515

*By clinic*

| Item | Value |
| --- | --- |
| DMM-3 (best) | 0.825 |
| RYD-1 (largest) | 0.760 |
| RYD-4 | 0.714 |
| TAF-2 | 0.515 |

- TAF-2: 522 appointments, 103 no-shows, no-show rate 19.7%
- Its rate is ordinary, and the model's mean prediction there (18.8%) is right
- The **ranking** is what fails: 0.515 is close to a coin
- Recall at TAF-2: 15.5%, against 42.5% overall

#### [day3#slice-intervals] A small slice needs an interval before it is called a failure

*Real or noise*

| Weakest slice of each family | Rows | ROC AUC | 95% interval |
| --- | --- | --- | --- |
| Clinic TAF-2 | 522 | 0.515 | 0.449 to 0.576 |
| Channel: referral | 666 | 0.680 | 0.631 to 0.727 |
| Age band 0 to 17 | 1,624 | 0.708 | 0.675 to 0.739 |

- Overall: 0.737. The interval of the age band contains it; the referral interval just misses it
- The whole interval of TAF-2 lies far below every other clinic: a real gap
- The interval is a bootstrap: resample the slice's rows 500 times, rescore each time

#### [day3#who-is-affected] The same threshold treats age groups differently

*Errors land on people*

| Age band | No-show rate | Recall | False alarms |
| --- | --- | --- | --- |
| 18 to 29 | 27.8% | 54.9% | 24.5% |
| 45 to 64 | 16.7% | 37.7% | 11.2% |
| 65 and over | 11.2% | 21.8% | 5.6% |

- The ranking is equally good in each band (0.72 to 0.74)
- One threshold on different base rates gives different error rates
- A needless reminder is a mild harm; a missed one costs an older patient a visit
- Whether this is acceptable is a decision for the clinic, made with this table

#### [day3#proxy] Dropping a column does not drop what it carries

*Left out, and still present?*

- `nationality_group` was left out on Day 1
- `district` stayed: could it stand in for the dropped column?
- A **proxy** is a feature from which a protected attribute can be guessed

- **In this data.** Spread of one group's share across districts: 0.119. With the group shuffled: 0.085. The district carries a little of it, not much.

> **Auditing needs the attribute you do not model with.** Agree with the data protection officer who may use it.

#### [day3#check-slices] Which slice do you report as a failure?

*Checkpoint*

**Question:** Overall ROC AUC: 0.737. Slice P: 40 rows, 0.61, interval 0.38 to 0.83. Slice Q: 522 rows, 0.515, interval 0.449 to 0.576. Slice R: 1,624 rows, 0.708, interval 0.675 to 0.739. What do you report?

- A. Q is a real failure; P needs more data; R is within noise of the overall score
- B. P and Q are both failures, since both are well below 0.737
- C. All three are failures: none reaches the overall score
- D. None: slices are too small to say anything

#### [day3#lab-3-3] Errors by clinic, age band and channel

Lab 3.3 · 25 min

Break errors down by clinic, age band and booking channel, put an interval on the weakest slices and name the worst one.

[D3_3_slices.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_3_slices.ipynb)

- [ ] Overall errors at the operating threshold (4 min)
- [ ] A slice table: counts, rates and ranking (7 min)
- [ ] Three families of slices (5 min)
- [ ] Intervals for the weakest slices (5 min)
- [ ] Name the worst slice; say who is affected (4 min)
- [ ] ✱ Stretch: Is the district a proxy for nationality group?

### Session 4: Fixing one failure

#### [day3#s4] Fixing one failure

*Session 4*

- Turn a failing slice into a testable hypothesis
- Test one feature or data change against the unchanged model
- Report the effect of a change on every slice, not only the target

#### [day3#from-slice-to-hypothesis] A failing slice is a question; a hypothesis makes it testable

*After the table*

1. **1 · Look** What is different about the rows of the slice?
2. **2 · Suppose** "The model fails here because it lacks X"
3. **3 · Change one thing** Give it X, refit, score every slice again

> **What goes wrong.** Trying a bigger model on the whole table. The failure is local; more capacity everywhere moves the average and leaves the slice where it was.

#### [day3#two-suspects] Two things are different at TAF-2

*Looking at TAF-2*

- **Suspect A: missing distance.** 64% of its rows have no `distance_km`, against 6% elsewhere. The model may be missing a signal it uses in every other clinic.
- **Suspect B: the hour of the slot.** No-show rate by slot hour, TAF-2: 47.6% before 10, 7.1% in the middle of the day, 37.4% from 19 on. Elsewhere: 18% at every hour.

The model has never been given the hour: it was left out of the feature list on Day 1.

#### [day3#change-a] The obvious suspect is tested first, and it is not the cause

*Change A*

| Item | Value |
| --- | --- |
| TAF-2, unchanged | 0.515 |
| TAF-2, distance filled | 0.562 |
| Overall, distance filled | 0.739 |

- Missing distance is filled with the median of the patient's district
- After the fill, 1% of the clinic's rows still lack it
- TAF-2 moves from 0.515 to 0.562: inside its own interval of 0.449 to 0.576
- Verdict: no measurable effect; the change is dropped

#### [day3#change-b] One column the model was never given repairs the slice

*Change B*

| Item | Value |
| --- | --- |
| TAF-2, unchanged | 0.515 |
| TAF-2, with the slot hour | 0.718 |
| Overall, with the slot hour | 0.744 |

- `hour` joins the numeric features; nothing else changes
- TAF-2: +0.203, far outside its interval
- The trees can now split on "TAF-2 and an early or late slot"
- A linear model with the same column gains nothing: it cannot combine the two

#### [day3#every-slice] A fix is reported on every slice, not only the one it was aimed at

*Before keeping a change*

| Slice | Before | Change B | After |
| --- | --- | --- | --- |
| Clinic TAF-2 | 0.515 | +0.203 | 0.718 |
| Age band 0 to 17 | 0.708 | +0.012 | 0.720 |
| Channel: referral | 0.680 | 0.000 | 0.681 |
| Clinic JED-1 | 0.721 | -0.004 | 0.716 |
| Clinic RYD-4 | 0.714 | -0.004 | 0.710 |

- 22 slices checked; the largest fall is 0.004
- Saving when the desk calls the top quarter: SAR 1,361 becomes SAR 1,536 per 1,000

#### [day3#fix-report] The fix report says what was tried, what was kept and what is not yet known

*What you hand over*

- **Fix report for TAF-2.** **Target:** TAF-2, ROC AUC 0.515. **Change A,** distance filled from the district: 0.562 at TAF-2, inside the noise; dropped. **Change B,** slot hour added: 0.718 at TAF-2; overall 0.737 to 0.744; largest fall in any other slice 0.004; kept. **Limit:** measured once, on months 17 to 20.

> **The limit is honest.** The hypothesis was formed and tested on the same four months. Tomorrow's paired comparison checks the change over the five folds.

#### [day3#check-fix] Do you keep this change?

*Checkpoint*

**Question:** A change aimed at one clinic lifts its ROC AUC from 0.52 to 0.70. Overall the score rises by 0.004. For patients aged 65 and over it falls from 0.725 to 0.650. What do you report?

- A. Keep it: the target slice and the overall score both improved
- B. Keep it: what matters is that the overall score did not fall
- C. Not yet: report the fall for older patients and look for its cause before deciding
- D. Drop it and do not mention it: it harmed a slice

#### [day3#lab-3-4] One change, every slice

Lab 3.4 · 25 min

Test one feature or data change aimed at the worst slice named in a supplied error table and report its effect on all slices.

[D3_4_fix_one_failure.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_4_fix_one_failure.ipynb)

- [ ] Read the supplied error table; write a hypothesis (4 min)
- [ ] Change A: fill missing distance from the district (6 min)
- [ ] Change B: give the model the slot hour (6 min)
- [ ] The effect on every slice (5 min)
- [ ] The fix report: keep or drop each change (4 min)
- [ ] ✱ Stretch: Recent months weighted more

#### [day3#wrap-up] Three things to keep

*Day 3*

- **The decision picks the metric.** Four counts, two ratios, one threshold. At the desk's capacity 38.8% of calls hit: the SAR 321 loss of Day 1 became a saving of SAR 1,361.
- **Probabilities must be true.** A threshold from the cost table works on calibrated scores only: 20% of patients called, against 84% on inflated ones.
- **Averages hide groups.** 0.737 overall, 0.515 at one clinic. The obvious cause was wrong; one missing column was right, and it was checked on every slice.

#### [day3#next] Day 4 · Compare and report

*Next*

Is the boosted model with the hour really better than the logistic baseline, or did four months flatter it? Tomorrow puts an interval on the difference.

- Keep `artifacts/`: the fix report is tomorrow's hypothesis
- Read the three capstone briefs in `labs/capstone/README.md`; you choose one tomorrow

## Day 4: Compare and report

A difference with an interval, a search that does not fool you, and results anyone can re-run

#### [day4#title] Compare and report

*SDAIA Academy · Machine Learning Foundations and Model Evaluation*

Day 4: A difference with an interval, a search that does not fool you, and results anyone can re-run

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-201

#### [day4#agenda] Compare and report

*Today*

- **Session 1 · Is the challenger better**: Two models, the same rows: the difference, its interval, and the smallest difference worth acting on.
- **Session 2 · Searching without fooling yourself**: A search picks the luckiest setting as well as the best one; nested validation prices the luck.
- **Session 3 · Regression in the same frame**: A number in place of a class: the same frame, pipeline and validation, with errors in minutes.
- **Session 4 · Reproducible results and a model card**: A result is a script, a seed, a locked environment and a clean clone; the model card says what it is for.

#### [day4#review-day3] Where does the threshold come from?

*Review of Day 3*

**Question:** A call costs SAR 12. A call to a would-be no-show rescues a SAR 150 slot three times in ten. Above which no-show probability does a call pay, and what must be true of the model's scores?

- A. Above 0.5; nothing else is needed
- B. Above 0.08; the scores must rank well
- C. Above 0.267; the scores must rank well
- D. Above 0.267; the scores must be calibrated probabilities

#### [day4#where-we-are] From "it scored higher" to "it is better, by this much, and here is how to check"

*Today*

1. **Frame and prepare**: Decision, baseline, pipeline, history (Day 1)
2. **Models and validation**: Linear, boosted, three schemes, leaks (Day 2)
3. **Metrics and errors**: Curves, calibration, threshold, slices (Day 3)
4. **Compare and report**: Intervals, nested search, model card (Day 4)

The test months, 21 to 24, are opened once today, in the last lab, after every choice is made.

### Session 1: Is the challenger better

#### [day4#s1] Is the challenger better

*Session 1*

- Compute paired differences between two models on the same validation rows
- Put a bootstrap interval on a difference
- Judge a difference against a stated minimum effect

#### [day4#two-means] Two means and their spreads say almost nothing about the difference

*The naive comparison*

| Model, five time-ordered folds | Mean average precision | Spread over folds |
| --- | --- | --- |
| Baseline: logistic regression | 0.386 | 0.057 |
| Challenger: boosted trees | 0.398 | 0.059 |

- A difference of 0.012 between two models whose scores each vary by 0.057
- Read this way, the two are indistinguishable
- The reading is wrong: the spread is between **folds**, and both models met the same folds

#### [day4#paired] On the same rows, compare the differences, not the scores

*Pair them*

| Fold | Baseline | Challenger | Difference |
| --- | --- | --- | --- |
| 1 | 0.326 | 0.338 | +0.012 |
| 2 | 0.333 | 0.338 | +0.005 |
| 3 | 0.385 | 0.409 | +0.024 |
| 4 | 0.430 | 0.438 | +0.009 |
| 5 | 0.454 | 0.467 | +0.013 |

- **Paired.** The challenger is ahead in 5 of 5 folds. The spread of the **difference** is 0.007: eight times smaller than the spread of either score.
- **Why it works.** What makes a fold hard is the same for both models. Subtracting removes it and leaves what differs between them.

#### [day4#bootstrap] A bootstrap asks: with other patients, how different could this have been?

*How sure*

1. **1 · Resample** Draw the validation rows again, with replacement, inside each fold
2. **2 · Rescore both** Both models on the same drawn rows; keep the difference
3. **3 · Repeat** 400 times; the middle 95% of the differences is the interval

- No model is refitted: the predictions are fixed, only the rows change
- It works for any score: average precision, a saving in SAR, a recall
- Each draw uses the same rows for both models: a **paired** bootstrap

#### [day4#two-intervals] The difference is real, in ranking and in riyals

*The result*

| Challenger minus baseline | Difference | 95% interval |
| --- | --- | --- |
| Average precision, mean of folds | +0.0124 | +0.0059 to +0.0198 |
| Saving per 1,000 appointments, top quarter called | SAR +116 | SAR +46 to +201 |

- Neither interval contains zero: the boosted model is better
- The interval in SAR is the one a manager can use
- Savings: SAR 917 for the baseline, SAR 1,034 for the challenger, per 1,000

#### [day4#minimum-effect] A minimum effect, stated in advance, gives three verdicts

*Better by enough?*

- **Adopt.** The whole interval is above the minimum.
- **Undecided.** The interval contains the minimum.
- **Keep the baseline.** The whole interval is below the minimum.

> **Hadir.** The patient access manager's minimum is SAR 150 per 1,000 appointments. The interval is SAR +46 to +201: it contains 150. Verdict: **undecided**.

- A change of model costs a review, a deployment and a risk; the minimum prices them
- It is set by the owner of the decision, before the comparison is run

#### [day4#memo] The comparison memo fits on one page

*What you hand over*

| Section | What it says for Hadir |
| --- | --- |
| **Question** | Does the challenger beat the baseline by at least SAR 150 per 1,000? |
| **Method** | Same features, same 21,351 rows of five folds; paired bootstrap, 400 resamples, seed 201 |
| **Result** | SAR +116, interval +46 to +201 |
| **Verdict** | Better than the baseline; undecided against the minimum |
| **Limits** | Rows of one patient resampled independently; one comparison planned and run |

> **What goes wrong.** Ten comparisons are run and the one with a clear interval is reported. Say how many were run.

#### [day4#check-interval] What is the verdict?

*Checkpoint*

**Question:** A challenger saves SAR 90 more per 1,000 than the baseline, with a 95% interval of SAR +60 to +120. The owner's minimum effect is SAR 150. What do you report?

- A. The challenger is better, and not by enough: keep the baseline
- B. Adopt the challenger: the interval does not contain zero
- C. Undecided: collect more data
- D. There is no difference between the two models

#### [day4#lab-4-1] A paired bootstrap

Lab 4.1 · 25 min

Run a paired bootstrap over validation folds, report the difference between challenger and baseline with a 95% interval and judge it against the clinic's minimum effect.

[D4_1_paired_bootstrap.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_1_paired_bootstrap.ipynb)

- [ ] Fold scores of both models and their differences (5 min)
- [ ] Paired bootstrap of the ranking difference (7 min)
- [ ] The same for the saving in SAR (5 min)
- [ ] Against the minimum effect: the verdict (4 min)
- [ ] The one-page comparison memo (4 min)
- [ ] ✱ Stretch: Resample patients in place of rows

### Session 2: Searching without fooling yourself

#### [day4#s2] Searching without fooling yourself

*Session 2*

- Explain why the best score of a search is an optimistic estimate
- Run a small search with nested validation
- Compare a tuned model with the untuned one on folds the search never saw

#### [day4#settings] A search tries settings you would otherwise guess

*Hyperparameters*

- A **hyperparameter** is set before training: the penalty, the number of leaves
- A **search** fits the model at several settings and keeps the best on validation
- You did one by hand in Lab 2.1: five strengths
- Grid: every combination. Random: a fixed number of draws

| The grid of Lab 4.2 | Values |
| --- | --- |
| Leaves per tree | 7, 15, 31 |
| Minimum rows per leaf | 20, 100 |
| Settings | 6 |

#### [day4#winners-curse] The best of forty equal models looks better than it is

*The trap*

|  | Winner | Average of forty | Lead |
| --- | --- | --- | --- |
| Months 17-18, used to choose | 0.4367 | 0.4240 | +0.0127 |
| Months 19-20, fresh | 0.4359 | 0.4399 | -0.0039 |

- Forty copies of one model's predictions, each with a little noise: equally good by construction
- On the rows used to choose, the winner leads by 0.013
- On fresh rows the lead is gone
- The lead was **selection**, not skill

#### [day4#score-used-twice] A score used to choose can no longer be used to report

*Why*

- **What the best score contains.** The quality of the setting, plus the luck of that setting on those rows. Choosing the maximum selects for both.
- **The rule.** Rows that helped to make a choice are spent. The estimate comes from rows that took no part in any choice.

> **What goes wrong.** "We tuned on the validation folds and report the best validation score." The reported number is the one figure in the search known to be flattering.

#### [day4#nested] Nested validation: the search runs inside each training block

*The honest design*

1. **1 · Outer fold** Set aside a later block of months; the search never sees it
2. **2 · Inner folds** Search on time-ordered folds inside the training months; pick the winner
3. **3 · Score once** Refit the winner on the training months; score the outer block

- Repeat for each outer fold: the winner may differ from fold to fold
- The outer scores estimate the **procedure** "search, then fit", not one setting
- The cost: the number of inner fits, times the number of outer folds

#### [day4#nested-result] The search chose a different setting each time and bought nothing

*The result*

| Outer fold | Chosen: leaves, minimum rows | Tuned, outer score | Untuned, outer score |
| --- | --- | --- | --- |
| Months 15-16 | 7, 100 | 0.4033 | 0.4087 |
| Months 17-18 | 7, 20 | 0.4437 | 0.4384 |
| Months 19-20 | 7, 20 | 0.4671 | 0.4669 |
| Mean |  | 0.4380 | 0.4380 |

> **Tuned minus untuned:** +0.0000 average precision, 95% interval -0.0035 to +0.0037. The course keeps the untuned settings.

#### [day4#search-habits] Three rules for any search

*Habits*

- **Budget first.** Decide how many settings you will try before you start, and report the number.
- **Untuned in the table.** The untuned model stays in the results, on the same outer folds, with a paired interval.
- **Test stays closed.** The test set is not an outer fold. It is opened once, after the search, the features and the threshold are fixed.

#### [day4#check-nested] Which number goes into the report?

*Checkpoint*

**Question:** A colleague tries 60 settings on five validation folds. The best setting scores 0.412; the untuned model scored 0.398 on the same folds. What may the report say?

- A. Tuning raises the score from 0.398 to 0.412
- B. Tuning has no effect; 0.412 is pure luck
- C. Nothing yet about the gain: score the chosen setting on folds the search never saw
- D. Score all 60 settings on the test months and report the best

#### [day4#lab-4-2] A nested search

Lab 4.2 · 25 min

Run a small hyperparameter search with nested validation and compare it with the untuned model.

[D4_2_nested_search.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_2_nested_search.ipynb)

- [ ] The untuned model on the outer folds (4 min)
- [ ] A grid of six settings on inner folds (7 min)
- [ ] The winner's curse: the best of forty equal models (4 min)
- [ ] The nested estimate on the outer folds (6 min)
- [ ] Tuned against untuned, with an interval (4 min)
- [ ] ✱ Stretch: A random search with the same budget

### Session 3: Regression in the same frame

#### [day4#s3] Regression in the same frame

*Session 3*

- Frame a regression task with its target, unit and moment
- Score a regression with mean absolute error against a median baseline
- Reuse one preparation pipeline for a second target

#### [day4#regression-frame] A second question from the clinics, in the same frame

*A number in place of a class*

- **Target.** `waiting_minutes`: minutes between arrival and the start of the consultation.
- **Unit.** One **attended** appointment. A patient who did not come has no wait: 31,812 rows in the development months.
- **Moment.** The evening before, to tell patients what to expect and to plan the day's staffing.

Predicting a number is **regression**. Everything from Days 1 to 3 carries over; only the model's last step and the score change.

#### [day4#regression-baseline] The baseline of a regression is a constant, and the right constant is the median

*Before any model*

| Baseline | MAE, minutes | RMSE, minutes |
| --- | --- | --- |
| The median of all training rows | 10.60 | 14.87 |
| The median of the clinic | 10.04 | 14.01 |

- **MAE**: the average miss in minutes. **RMSE** squares each miss, so the longest wait, 146 minutes, weighs like many ordinary ones
- Waits have a long tail: median 19 minutes, mean 21.7
- The median is the constant with the smallest absolute error; the mean, the smallest squared error
- The clinic's median is the rule baseline; medians come from the training months of each fold

#### [day4#same-pipeline] The same preparation, a different last step

*Reuse*

```python
# file: Lab 4.3
NUMERIC = ["hour", "booked_load", "lead_days", "age"]   # all known the evening before
LOW, HIGH = ["clinic", "service", "booking_channel", "weekday"], ["doctor_id"]

def cv_predict(model, scale):
    pipe = U.make_pipeline(model, numeric=NUMERIC, low=LOW, high=HIGH, scale=scale)
    return U.oof_number(pipe, dev, folds, "waiting_minutes")

ridge   = cv_predict(Ridge(alpha=1.0), scale=True)
boosted = cv_predict(U.boosted_regressor(), scale=False)
```

- Imputation, encoding and scaling are the same steps; only the column lists change
- **Ridge** is linear regression with the L2 penalty of Lab 2.1
- The folds are the same time-ordered folds

#### [day4#regression-results] The model cuts the error by 12%; most of the wait stays unpredictable

*The results table*

| Method | MAE, minutes | Spread over folds | RMSE, minutes |
| --- | --- | --- | --- |
| Median of all training rows | 10.60 | 0.31 | 14.87 |
| Median of the clinic | 10.04 | 0.29 | 14.01 |
| Ridge regression | 9.51 | 0.22 | 12.63 |
| Boosted trees | 8.94 | 0.21 | 12.08 |
| Boosted trees, absolute-error objective | 8.82 | 0.22 | 12.37 |

> **Train for the score you report.** The model trained on absolute error wins on MAE and loses on RMSE; the one trained on squared error does the opposite.

#### [day4#regression-slices] Slices work the same way, in minutes

*Where it is wrong*

| Item | Value |
| --- | --- |
| RYD-3 (median wait 15) | 6.8 min |
| RYD-1 (17) | 7.8 min |
| RYD-2 (26) | 11.3 min |
| JED-3 (31) | 13.4 min |

- Mean absolute error by clinic, boosted model
- The error is largest where the waits are longest
- By hour: 10 to 11 and 17 to 19 are the hard slots (10.2 and 10.4 minutes)
- An error of 13 minutes on a wait of 31 is not worse service than 7 on 15: compare like with like

#### [day4#forecast-frame] A forecast is a regression whose rows are months, split by time

*A number per month*

- **Target and unit.** Tests run by Rayhan's laboratory, per panel and month: five panels, 48 months.
- **Moment.** The end of month 36, for each of months 37 to 48: reagent orders are placed a year ahead.
- **Split.** Months 1 to 36 build the forecast; months 37 to 48 score it. Never a shuffled month.

| Vitamin D tests | Oct | Jan | Apr | Jul |
| --- | --- | --- | --- | --- |
| Months 13 to 24 | 809 | 1,180 | 792 | 579 |
| Months 25 to 36 | 1,053 | 1,336 | 883 | 660 |

#### [day4#seasonal-naive] Same month last year, adjusted for growth, is the number to beat

*The baselines of a forecast*

| Baseline, for month *t* | Uses | Vitamin D, MAE |
| --- | --- | --- |
| Last value | month 36, for every month | 259 |
| Seasonal naive | month *t* - 12 | 110 |
| Seasonal naive × growth | month *t* - 12 × (months 25-36 / months 13-24) | 86 |

- Last value misses the season: it says 817 for a January that brings 1,487
- Seasonal naive keeps the season and lags the trend by a year of growth
- The growth factor, 1.13 here, comes from history only

#### [day4#forecast-by-category] One total hides the panel the forecast cannot follow

*Error per category*

| Panel | Last value | Seasonal naive | × growth |
| --- | --- | --- | --- |
| Blood count | 10.8% | 8.1% | 5.0% |
| HbA1c | 11.3% | 12.3% | 5.2% |
| Lipid panel | 10.6% | 6.7% | 8.1% |
| Vitamin D | 24.9% | 10.5% | 8.3% |
| Thyroid | 28.0% | 27.3% | 24.9% |

Error as a share of the panel's mean, months 37 to 48. Thyroid fails under every baseline: its level changed in month 41.

#### [day4#check-regression] Is this regression model worth having?

*Checkpoint*

**Question:** A model predicts delivery time with a mean absolute error of 9 minutes on time-ordered folds. Always predicting the median of the training months gives 9.4 minutes. What do you conclude?

- A. The model is good: 9 minutes is a small error
- B. It barely beats a constant: the features carry little signal, or the frame is wrong
- C. Report the squared error instead, where the model may look better
- D. Use a larger model: the error will fall

#### [day4#lab-4-3] Predict waiting time

Lab 4.3 · 25 min

Predict waiting time with the same pipeline and report mean absolute error against a median baseline.

[D4_3_waiting_time.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_3_waiting_time.ipynb)

- [ ] The target and its rows: attended appointments (4 min)
- [ ] The median baseline: two error measures (5 min)
- [ ] A linear and a boosted regressor in the pipeline (8 min)
- [ ] Errors by clinic and by hour (4 min)
- [ ] The results table and one line for operations (4 min)
- [ ] ✱ Stretch: Predict the 80th percentile of the wait

### Session 4: Reproducible results and a model card

#### [day4#s4] Reproducible results and a model card

*Session 4*

- Record the seed and the environment a result depends on
- Re-run an experiment from a clean clone and compare the numbers
- Draft a model card that states use, limits and who is harmed by each error

#### [day4#what-a-result-is] A result that cannot be re-run is an anecdote

*The last habit*

- A reviewer, an auditor or you in six months must get the same numbers
- A notebook run cell by cell, in some order, on some day, is not evidence
- A **result** is four things kept together

| Part | For Hadir |
| --- | --- |
| A script | `reproduce.py`: from the raw export to the table |
| A seed | 201, passed to everything random |
| A locked environment | `uv.lock`: 112 packages, exact versions |
| A clean clone | Proof that nothing lives only on your laptop |

#### [day4#seed-and-lock] Fix the randomness and the versions, and say which you fixed

*Two sources of drift*

- **The seed.** Sampling of rows and columns, the order of data, the bootstrap: each takes a seed. One value, set in one place, passed everywhere. Two runs then agree to the last digit.
- **The lock file.** `uv sync --locked` installs the versions recorded in `uv.lock`. A new release of a library can move a result without one line of your code changing.

> **In Colab the versions are Colab's.** Record them in the result, and expect the last decimals to differ from a locked laptop.

#### [day4#clean-clone] Clone into an empty folder and run it there

*The proof*

```bash
# file: a terminal
git clone <your repository> fresh
cd fresh/labs
uv sync --locked
uv run --locked python reproduce.py --out artifacts/clean.json
```

| Compared | Largest difference in a fold score |
| --- | --- |
| Two runs, same seed, same folder | 0.000000 |
| Working folder against a clean clone | 0.000000 |

#### [day4#test-once] Opened once, after every choice: months 21 to 24

*The test months*

| Method | Folds: average precision (spread) | Test: average precision | Test: ROC AUC | Test: saving per 1,000 |
| --- | --- | --- | --- | --- |
| Rule: channel and lead time | 0.220 (0.027) | 0.264 | 0.597 | SAR 97 |
| Logistic regression | 0.386 (0.057) | 0.477 | 0.745 | SAR 1,975 |
| Boosted trees | 0.398 (0.059) | 0.500 | 0.762 | SAR 2,134 |

- The order of the three methods is the order the folds gave
- The test scores are higher: the base rate is 0.213 and the histories are longer
- By clinic on the test months: from 0.718 (DMM-1) to 0.805 (TAF-1). TAF-2 is no longer the weakest

#### [day4#model-card] A model card says what the model is for, and what it is not for

*What travels with the model*

| Section | For Hadir |
| --- | --- |
| **Intended use** | Rank tomorrow's booked appointments for the reminder-call desk |
| **Not for** | Refusing, delaying or overbooking an appointment; any decision about care; same-day bookings |
| **Data and validation** | Synthetic, 24 months; five time-ordered folds; test opened once |
| **Where it is weaker** | New patients; referrals; after a change such as the booking app in month 15 |
| **Who is harmed by each error** | Next slide |
| **Reproduce** | Two commands and a seed |

#### [day4#who-is-harmed] Each error has someone on the other end

*Two errors, two groups of people*

- **Missed no-show.** The slot stays empty. The clinic loses a visit, and a patient on the waiting list loses an appointment they could have had. Patients of a clinic where the model ranks badly carry more of this.
- **Needless call.** A patient who was coming is interrupted and may feel distrusted. The desk spends a call it could have made elsewhere. Groups that are flagged more often get more of these calls.

> **Name people, not only costs.** The cost table prices the errors for the clinic. The model card says who else pays.

#### [day4#handover] Preparation and model leave as one file

*The hand-over*

```python
# file: Lab 4.4
import joblib

joblib.dump(pipe, "artifacts/hadir.joblib")      # preparation and model together
hadir = joblib.load("artifacts/hadir.joblib")    # 287 KB
hadir.predict_proba(tomorrow)[:, 1]              # raw rows in, probabilities out
```

- Whoever serves the model re-implements nothing: no second copy of the imputation to drift
- The file is tied to the library versions in the lock file
- A file written this way is code as well as data: load only files you produced

#### [day4#check-reproduce] Why does the reviewer get other numbers?

*Checkpoint*

**Question:** A reviewer clones your repository, runs your script with your seed and gets an average precision of 0.391 where your README says 0.398. Your own two runs agree exactly. What do you check first?

- A. Whether the reviewer installed from the lock file, and whether every input is in the repository
- B. The seed: randomness explains a difference of this size
- C. Nothing: change the README to 0.391
- D. The model: boosted trees are unstable

#### [day4#lab-4-4] Reproduce, model card, capstone choice

Lab 4.4 · 25 min

Lock the environment, re-run from a clean clone and draft the model card, then choose the capstone dataset.

[D4_4_reproduce_model_card.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_4_reproduce_model_card.ipynb)

- [ ] The environment against the lock file (4 min)
- [ ] Run the script twice with one seed (6 min)
- [ ] Re-run from a clean clone (6 min)
- [ ] Open the test set once; draft the model card (6 min)
- [ ] Choose the capstone dataset (3 min)
- [ ] ✱ Stretch: Change the seed: how far do the numbers move?

#### [day4#wrap-up] Three things to keep

*Day 4*

- **A difference has an interval.** SAR +116, from +46 to +201, against a minimum of 150: better, and undecided. Three verdicts, fixed in advance.
- **Choosing spends rows.** The best of a search flatters itself. On folds it never saw, the tuned model gained 0.0000.
- **A result can be re-run.** A script, a seed, a lock file, a clean clone; a model card that says what the model is not for.

#### [day4#capstone-brief] Your project: built and evaluated as you would ship it

*Day 5*

| Dataset | Question |
| --- | --- |
| Wadi Fitness Clubs | Which memberships will not be renewed? |
| Jisr Vehicle Inspection Centres | Which booked vehicles will fail? |
| Dar Al-Itqan Training Institute | Which enrolments will be dropped? |

- A public repository with a README that reports seven things: the template is `labs/capstone/TEMPLATE_README.md`
- Individual work; any assistant is allowed; you defend every number
- In the defence you predict the effect of one change, then re-run it

#### [day4#next] Day 5 · Capstone

*Next*

A supervised exit check on the fundamentals, then your defence: eight minutes, four of questions, one live re-run.

- Before the day: target, unit and moment; the baseline; the validation scheme and why; where you expect leakage
- Clone your own repository into an empty folder and run it once

## Capstone: Capstone: a prediction project and its defence

Each participant defends a tabular prediction repository: eight minutes to present, four to answer, including one re-run the assessor chooses

#### [capstone#title] Capstone: a prediction project and its defence

*SDAIA Academy · Machine Learning Foundations and Model Evaluation*

Capstone: Each participant defends a tabular prediction repository: eight minutes to present, four to answer, including one re-run the assessor chooses

AI Engineering Track · 4 teaching days + capstone day · 8 min talk and demo · 4 min Q&A · AE-201

#### [capstone#agenda] How the day runs

*Capstone*

- **The supervised exit check**: fundamentals by hand, without AI assistance
- **Expectations and final preparation**: the rubric, a last clean-clone run
- **Defences**: eight minutes each, then four minutes of questions with one live re-run
- **Review and closing**: peer feedback, the trainer's review, the follow-up task

#### [capstone#the-task] One prediction project, built and evaluated as you would ship it

*What you defend*

- One of three supplied synthetic datasets, or an approved public one
- A public repository: scripts, lock file, fixed seed
- A README that reports seven things (next slide)
- Individual work; any assistant allowed; you defend every number

| Dataset | Question |
| --- | --- |
| Wadi Fitness Clubs | Which memberships will not be renewed? |
| Jisr Vehicle Inspection Centres | Which booked vehicles will fail? |
| Dar Al-Itqan Training Institute | Which enrolments will be dropped? |

#### [capstone#readme-reports] Seven things a reviewer looks for, in this order

*The README reports*

1. **The baseline:** a rule, scored on the validation rows
2. **The chosen model,** with the baseline and one other model on the same folds
3. **The validation scheme,** and why the task needs it
4. **A leakage audit:** each leak, how found, score before and after
5. **Errors by subgroup:** at least three slices, one tested change
6. **A paired comparison** with a 95% interval and a minimum effect
7. **The limits** of the validation, and who is harmed by each error

#### [capstone#rubric] The rubric

*How the repository is scored*

| Item | Value |
| --- | --- |
| Framing and baseline | 15% |
| Pipeline and validation | 25% |
| Leakage audit | 20% |
| Metrics, threshold and error analysis | 25% |
| Comparison and reproducibility | 15% |

> **Measured beats claimed.** A number a reviewer can re-run from a clean clone scores; a sentence that says the model "performs well" does not.

#### [capstone#format] 8 minutes to present, 4 to answer

*Format*

- **1 · The decision.** Who decides what, when, at what cost of each error. Target, unit, moment. One slide.
- **2 · What you built.** Baseline, pipeline, validation scheme, the leaks you found. Show the results table.
- **3 · What you measured.** Threshold from costs, the worst slice and your fix, the comparison with its interval, the limits.

> **Peer feedback.** After each defence, everyone writes one strength, one question and one suggestion.

#### [capstone#live-rerun] Predict first, then re-run

*In the four minutes of questions*

1. **1 · The assessor changes one thing** A split (random in place of time-ordered) or a threshold
2. **2 · You predict the effect** Up or down, roughly how much, and why
3. **3 · You re-run it** From your repository, on this screen

Then you explain one result the assessor selects from your README.

#### [capstone#running-order] Who presents when

*Running order*

| # | Presenter | Project |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |
| 7 |  |  |
| 8 |  |  |

#### [capstone#final-prep] Final preparation · 20 minutes

*Before the first defence*

Clone your own repository into a new folder and run it once more. Open the README on this screen.

#### [capstone#now-presenting] Defence

*Now presenting*

##### Questions and re-run

#### [capstone#review] What the defences showed

*Trainer review*

- **Strongest patterns.** What several projects got right.
- **Common gaps.** What most projects would fix next.
- **One surprise.** Something nobody expected.

#### [capstone#follow-up] The follow-up: the comparison memo on a public dataset

*Within two weeks*

- Choose a public tabular dataset with a decision you can state
- One baseline, one challenger, the same folds
- A paired bootstrap, a 95% interval, a minimum effect stated in advance
- One page, from `labs/followup/MEMO_TEMPLATE.md`

- **It is tracked.** Send the repository link to the trainer. The memo's numbers must come back from a clean clone. The task completes the course.

#### [capstone#what-next] Keep going

*After the course*

- **Your project stays yours:** keep it reproducible and add the next slice, the next month of data, the next comparison
- **AE-205 Deploying AI Services:** the saved pipeline of Lab 4.4 becomes a containerised, monitored service
- **AE-202 Deep Learning and Generative AI Fundamentals:** the same evaluation habits, on models that learn their own features

#### [capstone#thanks] Thank you

*SDAIA Academy*

Machine Learning Foundations and Model Evaluation
