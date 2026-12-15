---
course: "Machine Learning Foundations and Model Evaluation"
code: "AE-201"
version: "2027.5.0"
scope: "course"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-201/"
---

# Machine Learning Foundations and Model Evaluation

Build a tabular prediction model and evaluate it the way it will be used: the task and its framing, a baseline, a pipeline, honest validation, labels you can trust, a threshold from costs, and a comparison with an interval

Participants build and evaluate a tabular prediction model the way it will be used. The course serves both the AI Engineering and the Data Science badges. On synthetic appointment data from a fictional clinic network they frame the prediction and choose the kind of task, prepare features inside one pipeline used for training and serving, set a baseline, move to regularised linear models and boosted trees tuned without fooling themselves, choose a validation scheme that matches time and patient grouping, find and remove planted leakage, pick metrics and a threshold from the cost of each error, analyse errors by slice, test whether the labels can be trusted, and compare models, including automated and pretrained challengers, with an interval rather than a single score, before and after a model is in use. Every result is reproduced from a script with a fixed seed and each version gets a model card.

- **Audience:** Practitioners. Graduates and early-career developers or analysts who have completed the FN courses or passed the placement test, software engineers moving into AI work, and analysts moving into data science.
- **Prerequisites:** FN-101 Python for Data and AI Work; FN-103 Mathematics for Machine Learning: Vectors, Gradients and Probability; FN-104 SQL and Data Wrangling; FN-105 How Machine Learning and Language Models Work; Writes Python functions and uses dataframes to filter, join and group a table; Computes a mean, a variance and a conditional probability by hand
- **Case study:** A private network of family clinics: A fictional private network of 12 family clinics in four Saudi cities (the case organisation). Participants work on 60,000 synthetic appointments over two years to build the no-show model, which ranks tomorrow's appointments by the risk of a no-show for the desk that makes reminder calls. All data are synthetic, generated with a fixed seed, with planted leakage, missing values, a change over time and one clinic where the first model fails.

## Outcomes

- LO1 (Awareness): Distinguish classification, regression and ranking tasks and random, grouped and time-ordered validation, and state which task type and scheme each described prediction task requires, given five short task descriptions with their data-collection process
- LO2 (Applied): Prepare a feature pipeline that checks invalid values, imputes with missing-value indicators, encodes categories including unseen ones and scales inside cross-validation, as one implementation for training and serving, given the clinic appointment table with missing values, dates and high-cardinality categories
- LO3 (Applied): Implement a baseline, a regularised linear model and a gradient-boosted tree model, tune with nested validation and score each on the same validation splits, given the prepared features and a time-ordered split
- LO4 (Applied): Analyse a dataset for target leakage and train-test contamination, including repeated use of the test set, and remove each problem found, given the appointment data with three planted leaks: a column recorded after the visit, repeated patients across splits and a future aggregate
- LO5 (Applied): Compute ranking, threshold and calibration metrics, read calibration by bands and choose an operating threshold from a stated cost of each error or a recall floor, given validation probabilities and the clinic's cost table for missed no-shows and needless reminder calls
- LO6 (Applied): Analyse errors by subgroup and slice, and the agreement of the labels themselves, to find where the model fails, then test one data or feature change aimed at the worst slice, given validation predictions joined to clinic, age band and booking channel and a doubly labelled audit sample
- LO7 (Performance): Evaluate whether a challenger model, including one from an automated tool or a vendor, beats the incumbent using a paired comparison on the same rows with a confidence interval and a stated minimum effect, before and after the model is in use, given two trained models, the validation folds and a minimum improvement set by the clinic

## Day 1: Frame and prepare

From a desk's question to a table a model can learn from, without reading the future

#### [day1#title] Frame and prepare

*SDAIA Academy · Machine Learning Foundations and Model Evaluation*

Day 1: From a desk's question to a table a model can learn from, without reading the future

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-201

#### [day1#agenda] Frame and prepare

*Today*

- **Session 1 · Frame the decision, then the task**: Target, unit and moment of prediction; the columns that exist then; the kind of task the decision needs.
- **Session 2 · Baselines before models**: Why a model needs a number to beat: the majority class, a rule on a card, and scores that suit a rare outcome.
- **Session 3 · Features in a pipeline**: Checks for invalid and missing values, then imputing, encoding nominal and ordered categories, and scaling in one object fitted on training rows only.
- **Session 4 · Time, history and one implementation**: Calendar and history features that never read the future, computed by one implementation in training and in serving.

#### [day1#course-map] The course at a glance

*Machine Learning Foundations and Model Evaluation*

#### [day1#four-days] Four days from a desk's question to a result anyone can re-run

*The course*

Day 5 is yours: a prediction project on another dataset, defended live.

#### [day1#case-clinic-network] A private network of family clinics wants to know whom to remind

*The case study*

- **The network.** 12 fictional family clinics in four cities; 60,000 synthetic appointments over 24 months.
- **The problem.** One appointment in six is missed without notice; the desk can call a quarter of tomorrow's.
- **The model.** Ranks tomorrow's appointments by no-show risk. You build it and defend it.

> **Synthetic, handled as health data.** No row describes a real person.

### Session 1: Frame the decision, then the task

#### [day1#s1] Frame the decision, then the task

*Session 1*

- State the target, the unit and the moment of a prediction from the decision it serves
- Separate the columns known at the moment of prediction from those recorded later, and justify the ones kept
- Choose classification, regression or ranking from what the decision needs, and compute MAE and MAPE by hand

Course map: Day 1 of 4, session 1 of 4

#### [day1#course-assumes] What this course assumes you know

*Refresher*

- A feature is a column the model reads; the label, or target, is what it predicts.
- Held-out rows score a model: in cross-validation, folds take turns as the validation set, to choose; the test set reports once.
- A **linear model** adds weighted columns; a decision tree splits rows by yes-or-no questions.
- Precision: the share of flagged rows that are positive. Recall: the share of positives flagged.
- Leakage: the model trains on what it will not have in use, so its score promises too much.

More depth: FN-105.

#### [day1#decision-first] A prediction is worth what the decision it changes is worth

*Start at the end*

1. **1 · The decision** Whom does the desk call this evening?
2. **2 · The prediction** How likely is each patient not to come?
3. **3 · The data** What is known about each appointment by then?

> **What goes wrong.** Teams start at step 3: the model answers a question nobody asked.

#### [day1#target-unit-moment] Three lines fix the task before any code

*The framing*

- **Target.** `no_show`: 1 when the patient did not come and did not cancel.
- **Unit.** One appointment, not one patient: one patient can be safe on Sunday, a risk on Thursday.
- **Moment.** The evening before, when the list is built: all the model reads must exist by then.

Change one and it is a different project.

#### [day1#known-at-the-moment] Every column starts to exist at some time

*When columns exist*

| Recorded | Columns in the export | The evening before |
| --- | --- | --- |
| At registration | `age`, `district`, `insurer`, `distance_km`, … | known |
| At booking | `clinic`, `service`, `booking_channel`, `booked_at`, … | known |
| After the appointment | `no_show`, `billed_sar`, `waiting_minutes` | does not exist yet |

> **The bill is the answer, written a day late.** A model given `billed_sar` scores near 100% on old data: **leakage**.

#### [day1#population] A fifth of the export cannot be scored the evening before

*Which rows*

| Item | Value |
| --- | --- |
| All 60,000 | 16.4% |
| Booked ahead: 48,359 | 18.0% |
| Same day: 11,641 | 9.8% |

- Same-day bookings allow no call the evening before
- They leave this model's **population**
- The rows you score: 18.0% no-shows

#### [day1#cost-of-errors] The two errors do not cost the same

*Two ways to be wrong*

| Error | What happens | Cost |
| --- | --- | --- |
| Missed no-show | Nobody called; the slot stays empty | SAR 150 |
| Needless call | A patient who was coming is called | SAR 12 |

> **Break-even.** A call saves the slot three times in ten, so it pays when *p* × 0.30 × 150 > 12: above a no-show probability of 0.267.

#### [day1#minimisation] Known is not the same as justified

*Responsible use*

- **Data minimisation:** use only the personal data the purpose needs
- `nationality_group` and `sex` are known and left out
- `patient_id` joins a history; it is never a feature
- `district` stays; Day 3 checks whether it stands in for a left-out column

- **Who decides.** The engineer proposes a reason per column. The data protection officer signs.

#### [day1#task-choice] The decision says what to predict: a class, a number or an order

*Which kind of task*

| The decision needs | Task | At the clinics |
| --- | --- | --- |
| A yes or no per row | Classification | Text this patient automatically? |
| A number per row | Regression | How many minutes will this patient wait? |
| An order, under a capacity | Ranking | Whom to call first, with 200 calls? |
| Groups, with no outcome column | Clustering (no label) | Which patients behave alike? |

The no-show model predicts a class, used as a ranking.

#### [day1#mae-mape] How far off is a predicted number, in minutes or in percent?

*Errors for a number*

| Appointment | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Actual wait, minutes | 12 | 25 | 3 | 40 | 18 |
| Miss against the median, 19 | 7 | 6 | 16 | 21 | 1 |
| Miss as a share of actual | 58% | 24% | 533% | 53% | 6% |

Mean absolute error (MAE) = 51 / 5 = 10.2 minutes.

Mean absolute percentage error (MAPE) = 135%, or 35% without appointment 3.

#### [day1#check-framing] Which framing serves the desk?

*Checkpoint*

**Question:** The desk builds tomorrow's call list each evening and calls a quarter of the patients. Which framing fits?

- A. One row per patient: will this patient miss any appointment this year?
- B. One row per appointment, at check-in: has the patient arrived?
- C. One row per appointment, the evening before: will the patient not come?
- D. One row per clinic day: how many patients will not come?

#### [day1#lab-1-1] Frame the no-show task

Lab 1.1 · 25 min

Write the target, unit and prediction time, mark the columns known then, decide which the clinic can justify, then name four task types and compute MAE and MAPE by hand.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_1_frame.ipynb)

- [ ] Read the export and its data dictionary (3 min)
- [ ] Write the target, the unit and the moment (4 min)
- [ ] Keep the rows the model can score at that moment (4 min)
- [ ] Mark the columns known at that moment (5 min)
- [ ] Data minimisation: which known columns to use (4 min)
- [ ] Task type, and MAE and MAPE by hand (5 min)
- [ ] ✱ Stretch: The break-even probability of a reminder call

### Session 2: Baselines before models

#### [day1#s2] Baselines before models

*Session 2*

- Build a majority-class baseline and say what its accuracy hides
- Write a rule baseline from two columns and score it as a ranking
- Price a call list with the desk's cost table

Course map: Day 1 of 4, session 2 of 4

#### [day1#majority-trap] "Everyone comes" is right four times in five and finds nobody

*Before any model*

- **80.5%** accuracy (share right) of "comes" for every appointment, months 17 to 20
- **0%** of no-shows found: the desk gets an empty list

The score every new model must beat, first from a simple rule, is the baseline.

> **What goes wrong.** Accuracy rewards the common class; the decision is about the rare one.

#### [day1#holdout-in-time] Hold out the latest months: the model will be used on later ones

*Where the holdout comes from*

| Item | Value |
| --- | --- |
| Months 1 to 16: 29,431 rows | 16.5% |
| Months 17 to 20: 8,988 rows | 19.5% |

- The rate rose between the blocks; a random split would hide it
- Months 21 to 24 are the **test set**: closed until Lab 4.4

#### [day1#rule-card] A card with fifteen rates is already a ranking

*A rule baseline*

| No-show rate in months 1 to 16, % | 1-2 days ahead | 3-7 | 8-14 | 15 or more |
| --- | --- | --- | --- | --- |
| App | 13.2 | 16.0 | 17.7 | 30.5 |
| Phone | 14.5 | 17.0 | 18.1 | 21.0 |
| Front desk | 6.7 | 14.3 | 14.8 | none |
| Referral | 14.2 | 13.4 | 17.0 | 18.1 |

Each appointment gets its cell's rate: no model, readable by a supervisor.

#### [day1#ranking-scores] Two ranking scores, two different floors

*Scoring a ranking*

| Score | Question it answers | Floor (random order) |
| --- | --- | --- |
| ROC AUC<br>area under the receiver operating characteristic curve | How often is a no-show ranked above a patient who came? | 0.50 |
| Average precision | How pure is the top of the list, at every depth? | the base rate, the share of no-shows: 0.195 here |

> **Read a score next to its floor:** 0.23 is weak at a base rate of 0.195, strong at 0.02.

#### [day1#capacity-and-saving] Scoring the card as a call list

*Scoring a decision*

| Call list for months 17 to 20 | Average precision | No-shows reached | Calls that hit | Saving per 1,000 |
| --- | --- | --- | --- | --- |
| Call nobody | 0.195 | 0% |  | SAR 0 |
| A random quarter | 0.203 | 26% | 20% | SAR -707 |
| The card's top quarter | 0.232 | 30% | 24% | SAR -321 |

> **The bar.** A call pays above a 26.7% hit rate; the card reaches 24%.

#### [day1#check-accuracy] What does 82% accuracy tell the director?

*Checkpoint*

**Question:** A vendor's no-show model is 82% accurate on months 17 to 20, where 19.5% of appointments were missed. What is the fair reading?

- A. Almost nothing: predicting "comes" for everyone scores 80.5%
- B. It finds 82% of the no-shows
- C. It is far better than chance, which is 50%
- D. 82% of its reminder calls reach a no-show

#### [day1#lab-1-2] Two baselines on a holdout

Lab 1.2 · 25 min

Build a majority-class and a simple rule baseline and score both on a time-ordered holdout: ranking, and the saving when the desk calls a quarter.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_2_baselines.ipynb)

- [ ] Split off a time-ordered holdout; read the base rate (4 min)
- [ ] The majority baseline and what it hides (5 min)
- [ ] A rule baseline: rate by channel and lead time (7 min)
- [ ] Score both: ranking and saving (5 min)
- [ ] The number to beat, in one line (4 min)
- [ ] ✱ Stretch: A "missed before" rule from the patient's history

### Session 3: Features in a pipeline

#### [day1#s3] Features in a pipeline

*Session 3*

- Run data checks for invalid values and missing values, and test whether missingness carries information
- Assemble imputation with indicator flags, encoding for nominal and ordered categories that accepts unseen ones, and scaling into one pipeline
- Run the pipeline inside cross-validation and pass a leakage test

Course map: Day 1 of 4, session 3 of 4

#### [day1#checks-first] Five minutes of checks save a week of wrong models

*Before training*

| Check | In the appointments | What you do |
| --- | --- | --- |
| Impossible values | 45 ages above 110 | Set to missing; tell the form's owner |
| Negative durations, repeated identifiers | 0 and 0 | Nothing; keep the checks |
| Missing shares | distance 9.9%, age 5.7%, insurer 4.2%, district 2.2% | Fill in later, from training rows |
| Number of categories | district 216, doctor 132, insurer 37 | Group rare values |

#### [day1#missing-not-random] Values are rarely missing by chance

*Missing values*

| Item | Value |
| --- | --- |
| Eleven clinics | 5% to 8% |
| C4-2 | 63% |

- Share of rows without `distance_km`, by clinic
- One clinic's registration form does not ask for the address
- "Missing" there means "patient of C4-2", not "unknown"

#### [day1#missing-flag-decision] Compare the outcome with the value missing and present

*Is the gap a signal?*

| Column, share missing | No-show if present | If missing | Gap, 95% interval |
| --- | --- | --- | --- |
| `last_hba1c` 28.6%: no test in a year | 0.167 | 0.346 | +0.16 to +0.20 |
| `weight_kg` 15.6%: scale skipped | 0.219 | 0.217 | -0.02 to +0.02 |

A 95% interval is built to hold the true gap 95 times in 100.

A flag earns its column when the gap carries the outcome and its cause persists at prediction time.

#### [day1#impute-encode-scale] Each preparation learns something from the data

*Three preparations*

- **Impute.** Fill a missing number with the median, add a 0/1 flag. **Learns:** the median.
- **Encode.** One-hot: one 0/1 column per category; rare values share one. **Learns:** the categories.
- **Scale.** Subtract the mean, divide by the spread. **Learns:** the mean and the spread.

> **Trees do not need scaling.** Linear models with a penalty do (Day 2).

#### [day1#high-cardinality] 216 districts need more care than four booking channels

*Many categories*

| Option | What it does | Risk |
| --- | --- | --- |
| Integer codes | Each district gets a number, 1 to 216 | Invents an order and distances |
| One-hot, every value | 216 columns, most almost empty | Noise |
| Group rare values | Values seen under 150 times share one column | Loses detail in small districts |
| Target encoding | Each district becomes its training no-show rate | Leaks unless fitted inside each fold |

The course groups: 90 columns reach the model in fold 1.

#### [day1#ordered-categories] Integer codes suit an ordered category, given in its order

*Ordered categories*

| Lead-time band, days | 1-2 | 3-7 | 8-14 | 15+ |
| --- | --- | --- | --- | --- |
| No-show rate, months 1-16 | 0.114 | 0.160 | 0.177 | 0.261 |
| Codes in order | 0 | 1 | 2 | 3 |
| Codes sorted as text (default) | 0 | 2 | 3 | 1 |

- **Linear model.** One weight: each band adds the same step. On the text codes, 15+ gets 0.158, not 0.261.
- **Tree.** A split such as "code ≤ 2" uses only the order. A wrong order needs extra splits.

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

- **Fitted encoder.** `OneHotEncoder(handle_unknown="ignore")`: the same batch gives **29** columns.
- **An unseen category.** A new channel `kiosk`: still 29 columns; its block is all zeros.

#### [day1#fit-on-train-only] Whatever is learnt from data is learnt from training rows only

*The one rule*

1. **1 · Split** Training and held-out rows of one fold
2. **2 · Fit** Median, categories, scale, model: on training rows
3. **3 · Apply** The fitted steps score the held-out rows

> **The shortcut.** Prepare the whole table, then split: every held-out row has shaped its own preparation.

#### [day1#pipeline-code] One object makes the rule impossible to break by accident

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

A pipeline fits the preparation and the model as one object.

#### [day1#leak-test] Spoil some held-out rows; the other predictions must not move

*A test, not a promise*

- **The shortcut.** An untouched held-out prediction moves by up to **0.455**.
- **The pipeline.** Largest change: **0.000000**. The test passes.

> **Keep the test.** `U.leakage_test` runs in seconds.

#### [day1#fold-scores] Five folds give a mean and a spread, and a floor per fold

*First model in the pipeline*

| Fold | Validation months | Training rows | Base rate | Average precision |
| --- | --- | --- | --- | --- |
| 1 | 11-12 | 17,068 | 0.165 | 0.247 |
| 2 | 13-14 | 20,967 | 0.138 | 0.224 |
| 3 | 15-16 | 25,175 | 0.188 | 0.257 |
| 4 | 17-18 | 29,431 | 0.194 | 0.279 |
| 5 | 19-20 | 33,791 | 0.197 | 0.300 |

A linear model, booking columns: mean 0.262, spread 0.029.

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

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_3_pipeline.ipynb)

- [ ] Data checks: missing shares and impossible values (4 min)
- [ ] The shortcut, and the leakage test that catches it (4 min)
- [ ] Assemble the pipeline: impute, encode, scale (8 min)
- [ ] Run it inside the folds (5 min)
- [ ] Pass the leakage test; record the fold scores (4 min)
- [ ] ✱ Stretch: Target encoding for the district, inside the pipeline

### Session 4: Time, history and one implementation

#### [day1#s4] Time, history and one implementation

*Session 4*

- Derive calendar features from two time stamps
- Compute history features from earlier rows only and prove with a time-travel test that they do not read the future
- Detect train-serve skew with a parity test between two implementations of a feature

Course map: Day 1 of 4, session 4 of 4

#### [day1#calendar-features] A time stamp is several features, all known at booking

*From two time stamps*

| Feature | From | Why it may matter |
| --- | --- | --- |
| `lead_days` | appointment date minus booking date | Old bookings are forgotten |
| `weekday` | day of the appointment | Weekends differ |
| `hour` | slot of the appointment | Early and late slots differ |

> **A model cannot read a date.** You turn it into calendar features.

#### [day1#history-idea] What a patient did before is the strongest signal you have

*The patient's past*

- **`prior_visits`.** Appointments before this one.
- **`prior_no_show_rate`.** The share of those missed, smoothed.
- **`days_since_last`.** Missing for a first visit.

History features aggregate earlier rows of the same patient.

#### [day1#future-in-feature] One line of pandas puts the future into every row

*The tempting line*

```python
# file: what not to write
# the patient's no-show rate ... over ALL of the patient's rows
df["patient_rate"] = df.groupby("patient_id").no_show.transform("mean")
```

- The rate contains the row's own outcome and every later one
- Brilliant on old data; tomorrow it cannot be computed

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

| History | Raw rate | Smoothed, overall rate 16% |
| --- | --- | --- |
| No earlier appointment | undefined | 16% |
| 1 earlier, missed | 100% | 37% |
| 10 earlier, 5 missed | 50% | 42% |
| 30 earlier, 15 missed | 50% | 47% |

(missed + 3 × overall) / (seen + 3)

#### [day1#time-travel-test] Change the future; the past must not notice

*A second test*

1. **1 · Compute** The features as they are
2. **2 · Rewrite the future** Flip outcomes from month 13 on
3. **3 · Compare** Months 1 to 12 must not change

> **The tempting line fails.** The honest version passes on all three features.

#### [day1#history-gain] What do three history columns add?

*History, measured*

| Item | Value |
| --- | --- |
| Booking columns only | 0.262 |
| With history | 0.386 |

- Mean average precision, five folds, same model
- Higher in every fold
- 24% of rows are first appointments: no history

#### [day1#train-serve-skew] Two correct implementations of one feature are one bug

*Training and serving*

| The booking app sends | Rows that differ | Average precision | Above break-even |
| --- | --- | --- | --- |
| Training code for both inputs |  | 0.439 | 17% |
| `lead_days` as whole 24-hour periods | 48% | 0.438 | 17% |
| `prior_no_show_rate` as a percentage | 100% | 0.247 | 100% |

> Train-serve skew: one feature computed two ways, in training and in serving. Fix: one shared implementation, and a parity test (same values from both) on real requests before release and monthly.

#### [day1#check-history] Which feature can the model use the evening before?

*Checkpoint*

**Question:** Four candidate features for an appointment on 14 May. Which exists when the list is made on 13 May?

- A. The patient's no-show rate over all appointments in the export
- B. The patient's no-show rate over appointments before 13 May
- C. The share of the clinic's patients who missed their slot on 14 May
- D. Whether the patient missed the follow-up visit booked for June

#### [day1#lab-1-4] Three history features and a parity test

Lab 1.4 · 25 min

Add three history features computed only from past appointments, pass the provided time-travel test, measure what the features are worth, then find the train-serve skew between two implementations of one feature.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_4_history.ipynb)

- [ ] Calendar features from the two time stamps (3 min)
- [ ] The tempting feature and the time-travel test (3 min)
- [ ] Prior visits and days since the last visit (5 min)
- [ ] Prior no-show rate: past only, smoothed (6 min)
- [ ] Pass the test and measure the gain (3 min)
- [ ] One feature, two implementations: a parity test (5 min)
- [ ] ✱ Stretch: A lag feature: missed the previous appointment

#### [day1#wrap-up] Three things to keep

*Day 1*

- **The decision rules.** Target, unit, moment and kind of task come from the decision.
- **A number to beat.** The card's calls lose SAR 321 per 1,000 appointments.
- **Tests, not promises.** Leakage, time-travel and parity tests.

#### [day1#next] Day 2 · Models and validation

*Next*

Two kinds of model, an honest search, and the question behind every score: how you split.

- Read the five task descriptions in `data/validation_tasks.json`

## Day 2: Models and validation

Two model families, a search that does not fool you, three ways to validate, and three leaks to find

#### [day2#title] Models and validation

*SDAIA Academy · Machine Learning Foundations and Model Evaluation*

Day 2: Two model families, a search that does not fool you, three ways to validate, and three leaks to find

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-201

#### [day2#agenda] Models and validation

*Today*

- **Session 1 · Linear models and regularisation**: Logistic regression as a weighted sum, and the penalty that keeps the weights honest.
- **Session 2 · Boosted trees and an honest search**: Many shallow trees against one deep one, what trees do outside the training range, and a search scored on folds it never saw.
- **Session 3 · The validation scheme decides the score**: Random, grouped and time-ordered validation answer different questions; the task decides which one is asked, and a small holdout needs more than one look.
- **Session 4 · Hunting leakage**: Where leakage enters, then the audit of a received notebook: three leaks, and three moves that find them.

#### [day2#review-day1] What did the leakage test of Lab 1.3 prove?

*Review of Day 1*

**Question:** You spoiled half of a fold's held-out rows. With the pipeline, no untouched held-out prediction moved. What does that show?

- A. The model is accurate on the held-out rows
- B. No statistic used for a held-out row was computed from held-out rows
- C. The model ignores impossible values
- D. No feature reads the patient's future appointments

#### [day2#where-we-are] The features are fixed; today the model and the split change

*Today*

1. **Frame and prepare** (Day 1)
2. **Models and validation** (Day 2)
3. **Metrics, errors and labels** (Day 3)
4. **Compare, adopt and report** (Day 4)

### Session 1: Linear models and regularisation

#### [day2#s1] Linear models and regularisation

*Session 1*

- Explain what a logistic regression's coefficients say after scaling
- Fit a model at several regularisation strengths and read the validation curve
- Choose a strength from validation folds, not from the training score

Course map: Day 2 of 4, session 1 of 4

#### [day2#logistic-sum] Logistic regression is a weighted sum, squeezed into a probability

*The linear model*

1. **1 · Weigh** Each prepared column times its weight, or coefficient
2. **2 · Add** The products and a constant make a score
3. **3 · Squeeze** The score becomes a probability

- Each column acts by itself: no "late slots matter only in one clinic"
- That limit is also its strength: a table anyone can read

#### [day2#coefficients] After scaling, the sizes of the coefficients can be compared

*Reading the model*

| Prepared column | Coefficient |
| --- | --- |
| `prior_no_show_rate` | +0.480 |
| `service`: dental | +0.328 |
| `booking_channel`: front desk | -0.321 |
| `lead_days` | +0.253 |

- Numeric columns are in units of their spread, so they compare
- A coefficient is an association in these rows, not a cause

#### [day2#why-penalty] With 253 columns, some weights fit the noise of the training months

*Too many columns*

> **Recap.** A model that learns the noise of its training rows overfits; one too simple for the pattern underfits.

- A district with 160 rows may show 30% by chance; the model believes it
- Regularisation charges a price for every large coefficient

- **One setting: `C`.** The inverse of the price. Small `C`: strong penalty, weights shrink. Large `C`: they grow.

> **What goes wrong.** Reading `C` the wrong way round.

#### [day2#strength-curve] Too strong underfits, too weak overfits, and the curve is flat between

*Five strengths*

| `C` | Penalty | Log loss, validation (lower is better) | Average precision, validation |
| --- | --- | --- | --- |
| 0.0001 | very strong | 0.4418 | 0.381 |
| 0.001 |  | 0.4201 | 0.385 |
| 0.01 |  | 0.4169 | 0.389 |
| 0.1 |  | 0.4184 | 0.386 |
| 10 | almost none | 0.4200 | 0.382 |

Log loss charges each probability given to what did not happen; confident and wrong costs most.

> **Choose on validation folds.** The training score improves with every loosening and would always pick the largest `C`. When settings tie, a rule fixed in advance picks the simplest.

#### [day2#l1-l2] L2 shrinks every weight; L1 sets most of them to zero

*Two penalties*

| Item | Value |
| --- | --- |
| L1, C = 0.001 | 2 of 253 |
| L1, C = 0.01 | 13 of 253 |
| L1, C = 0.1 | 55 of 253 |

- **L2** (the default): all shrink, none vanish
- **L1**: weak columns drop to exactly zero
- Which columns survive can change from fold to fold

#### [day2#check-penalty] Which strength do you report?

*Checkpoint*

**Question:** Five strengths: the training score is best at `C = 10`, the mean validation log loss at `C = 0.01`. Which goes into the pipeline?

- A. `C = 10`: it fits the data best
- B. `C = 1`: a compromise between the two
- C. `C = 0.0001`: the strongest penalty cannot overfit
- D. `C = 0.01`: it is chosen on rows the fit did not see

#### [day2#lab-2-1] Five regularisation strengths

Lab 2.1 · 25 min

Fit logistic regression at five regularisation strengths, plot validation score against strength and choose one.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_1_regularisation.ipynb)

- [ ] One strength: training against validation (5 min)
- [ ] Five strengths over the time-ordered folds (7 min)
- [ ] Plot validation score against strength (4 min)
- [ ] Count the coefficients an L1 penalty sets to zero (5 min)
- [ ] Choose the strength and say why (4 min)
- [ ] ✱ Stretch: Switch scaling off and watch the penalty change meaning

### Session 2: Boosted trees and an honest search

#### [day2#s2] Boosted trees and an honest search

*Session 2*

- Compare one deep tree with a boosted model on training and validation scores
- Explain why a tree model cannot extrapolate beyond the range of its training data
- Tune with nested validation and explain why the best score of a search, or of repeated looks at a test set, is optimistic

Course map: Day 2 of 4, session 2 of 4

#### [day2#one-tree] A tree asks yes-or-no questions until the rows in a leaf look alike

*A different family*

- Each split is one question about one column
- Splits combine: "late slot **and** this clinic"
- No scaling; missing values get their own branch

- **1.000** average precision of one unlimited tree on its training rows
- **0.222** on months 17 to 20, where the floor is 0.195

#### [day2#bias-variance] Wrong the same way every time, or differently every time

*Two kinds of error*

- **Bias.** Too simple for the pattern: a linear model facing an interaction.
- **Variance.** Follows the accidents of its training rows: the unlimited tree.

> **Read the two scores.** Training and validation both low: bias. Training high, validation low: variance.

#### [day2#boosting] Boosting adds small trees, each correcting the errors so far

*Many trees, in sequence*

> **Recap.** A random forest averages many deep trees, each grown on a random sample of the rows.

| Trees | Training | Validation |
| --- | --- | --- |
| 25 | 0.361 | 0.437 |
| 50 | 0.375 | 0.441 |
| 100 | 0.399 | 0.446 |
| 150 | 0.415 | 0.442 |
| 300 | 0.459 | 0.437 |
| 600 | 0.532 | 0.426 |

- Small trees (15 leaves), small steps (0.05)
- Training keeps rising; validation peaks and falls
- The number of trees is the setting to watch

#### [day2#beyond-the-range] What does each model predict for a busier day than any it was trained on?

*Outside the training range*

| Appointments booked that day | 4 | 8 | 10 | 14 | 16 |
| --- | --- | --- | --- | --- | --- |
| Actual mean wait, minutes | 19.5 | 22.6 | 24.1 | 27.2 | 26.7 |
| Linear, trained on loads up to 10 | 19.4 | 23.0 | 24.8 | 28.4 | 30.2 |
| Boosted, trained on loads up to 10 | 19.5 | 22.6 | 24.1 | 24.1 | 24.1 |

Predicting outside the training range is extrapolation. Past the last split a tree answers with its last leaf: flat. A line keeps going, right or wrong.

#### [day2#same-folds-table] Three methods on the same five folds: how much does the model family add?

*The results table*

| Method | Mean average precision | Spread over folds |
| --- | --- | --- |
| Rule: channel and lead time | 0.220 | 0.027 |
| Logistic regression, C = 0.1 | 0.386 | 0.057 |
| Boosted trees, 150 | 0.393 | 0.057 |

Both beat the card by 0.17. Boosted against linear: +0.007, better in every fold, by very little.

#### [day2#winners-curse] The best of forty equal models looks better than it is

*The trap in every search*

|  | Winner | Average of forty | Lead |
| --- | --- | --- | --- |
| Months 17-18, used to choose | 0.4367 | 0.4240 | +0.0127 |
| Months 19-20, fresh | 0.4359 | 0.4399 | -0.0039 |

- Forty noisy copies of one model: equally good by construction
- On fresh rows the winner's lead is gone: it was **selection**, not skill

#### [day2#score-used-twice] A score used to choose can no longer be used to report

*Rows that chose are spent*

- **Tuning on the test set.** "We tuned and report the best score": the one figure known to be flattering.
- **Re-reading the test set.** Each look that changes a feature or a setting turns the test set into validation.

> **The rule.** The estimate comes from rows that took no part in any choice. The test months stay closed until Lab 4.4, and are opened once.

#### [day2#nested] Nested validation: the search runs inside each training block

*The honest design*

1. **1 · Outer fold** Set aside a later block; the search never sees it
2. **2 · Inner folds** Search inside the training months; pick the winner
3. **3 · Score once** Refit the winner; score the outer block

The outer scores estimate the **procedure** "search, then fit", not one setting.

#### [day2#nested-result] The search chose the same setting three times, and gained nothing

*The result*

| Outer fold | Chosen: leaves, minimum rows | Tuned, outer score | Untuned, outer score |
| --- | --- | --- | --- |
| Months 15-16 | 7 leaves, 100 rows | 0.399 | 0.403 |
| Months 17-18 | 7 leaves, 100 rows | 0.437 | 0.433 |
| Months 19-20 | 7 leaves, 100 rows | 0.460 | 0.460 |
| Mean |  | 0.432 | 0.432 |

> **The course keeps the untuned settings.** Tuned minus untuned on the same outer rows: -0.004, +0.003 and 0.000; the folds differ from each other by 0.06.

#### [day2#check-nested] Which number goes into the report?

*Checkpoint*

**Question:** A colleague tries 60 settings on five validation folds. The best scores 0.412; the untuned model scored 0.398 on the same folds. What may the report say?

- A. Tuning raises the score from 0.398 to 0.412
- B. Tuning has no effect; 0.412 is pure luck
- C. Nothing yet about the gain: score the chosen setting on folds the search never saw
- D. Score all 60 settings on the test months and report the best

#### [day2#lab-2-2] Boosted trees and a nested search

Lab 2.2 · 25 min

Compare one deep tree with a boosted model, put the baseline, the linear and the boosted model in one table over the same folds, see the winner's curse in isolation and run a small nested search.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_2_boosting_search.ipynb)

- [ ] One deep tree and a boosted model: training against validation (5 min)
- [ ] The boosted model, tree by tree (4 min)
- [ ] Three models on the same folds: mean and spread (5 min)
- [ ] The winner's curse: the best of forty equal models (4 min)
- [ ] A nested search: inner folds choose, outer folds score (7 min)
- [ ] ✱ Stretch: Early stopping on a validation block

### Session 3: The validation scheme decides the score

#### [day2#s3] The validation scheme decides the score

*Session 3*

- Distinguish random, grouped and time-ordered validation
- Score one model under the three schemes and explain each gap
- State which scheme a described task requires, and when a small holdout needs repeated folds

Course map: Day 2 of 4, session 3 of 4

#### [day2#validation-imitates] A validation score is a rehearsal: it must imitate the way the model is used

*The question behind every score*

- Held-out rows stand for the rows the model will meet in use
- Later in time? New patients? The split must differ the same way

- **Two facts about the data.** 60,000 appointments of 12,164 patients: rows repeat people. 24 months in which the clinics changed.

#### [day2#three-schemes] Three ways to hold rows out ask three different questions

*Three schemes*

| Scheme | How rows are held out | The question it answers |
| --- | --- | --- |
| **Random** | Any row, by chance | More rows from the same people and months? |
| **Grouped** | All rows of a patient on one side | People it has never seen? |
| **Time-ordered** | Train earlier, validate later | The months after training? |

> **Read the scheme off the task:** how do the rows at use differ from the rows in hand?

#### [day2#random-overlap] Under random folds the model has already met 84% of its exam's patients

*What a random split hides*

| Item | Value |
| --- | --- |
| Random folds | 84% |
| Time-ordered folds | 79% |
| Grouped folds | 0% |

- Share of validation rows whose patient is also in training
- In use, 79% is real: most patients have been seen before

#### [day2#three-scores] The same model scores 0.666, 0.634 or 0.650, depending on the split

*One model, three estimates*

| Item | Value |
| --- | --- |
| Random folds | 0.666 |
| Patient-grouped folds | 0.634 |
| Time-ordered folds | 0.650 |
| The latest of them, months 15-16 | 0.635 |

- ROC AUC, boosted model, booking columns
- Random against grouped: 0.032 is the value of having met the patient

#### [day2#drift] A relationship the model learnt stopped being true in month 15

*Why the latest fold is lower*

| App bookings: no-show rate, % | Months 1-8 | 9-10 | 11-12 | 13-14 | 15-16 |
| --- | --- | --- | --- | --- | --- |
| 1 to 7 days ahead | 13.9 | 15.2 | 13.5 | 11.0 | 22.0 |
| 8 to 14 | 16.9 | 18.3 | 17.0 | 11.7 | 25.2 |
| 15 or more | 32.6 | 32.3 | 32.4 | 23.2 | 29.5 |

A random split mixes months 15 and 16 into training and never shows the break.

#### [day2#what-happened] Months 17 to 20 say which estimate was about which patients

*The referee*

| Estimate from months 1 to 16 | ROC AUC | What happened in months 17 to 20 | ROC AUC |
| --- | --- | --- | --- |
| Random folds | 0.666 | Returning patients (89% of rows) | 0.667 |
| Time-ordered folds | 0.650 | All rows | 0.660 |
| Patient-grouped folds | 0.634 | New patients (11% of rows) | 0.606 |

For the call list, time order: close, and it showed the break. For a new clinic, only grouping warns you.

#### [day2#small-holdout] A small holdout gives a noisy score; repeated folds steady it

*Few rows*

| One model, months 17 to 20 | Average precision: 90% of draws between |
| --- | --- |
| A random holdout of 300 rows | 0.348 and 0.561 |
| A random holdout of 3,000 rows | 0.414 and 0.472 |
| The mean of five folds of 300 | 0.417 and 0.496 |

With few rows and no time order, use repeated k-fold: new shuffles each time; report the mean and spread. In time order, use more and shorter validation blocks.

#### [day2#choose-scheme] Two questions choose the scheme

*From a task to a scheme*

1. **1 · Later?** Rows from after training: time order
2. **2 · New entities?** People or sites never seen: group by them
3. **3 · Neither?** One period, independent rows: random

> **What goes wrong.** Random five-fold by habit, because every library defaults to it.

#### [day2#check-scheme] Which scheme does this task need?

*Checkpoint*

**Question:** A model predicts whether a wound photo shows an infection: 9,000 photos of 600 patients, all from last month. It will be used on patients who join later this year. How do you validate?

- A. Random five-fold over the 9,000 photos
- B. Time-ordered: train on the first three weeks, validate on the last
- C. Grouped by patient: all photos of a patient on one side
- D. No split: with 9,000 photos the training score is reliable

#### [day2#lab-2-3] One model, three schemes

Lab 2.3 · 25 min

Score one model under random, patient-grouped and time-ordered splits, compare each estimate with what happened in the following months, and choose the scheme for five described tasks.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_3_validation_schemes.ipynb)

- [ ] Random five-fold on months 1 to 16 (5 min)
- [ ] Patient-grouped five-fold, and the overlap check (5 min)
- [ ] Time-ordered folds, read fold by fold (5 min)
- [ ] What happened next: months 17 to 20 (4 min)
- [ ] Five tasks: the scheme and the reason (6 min)
- [ ] ✱ Stretch: A gap of one month between training and validation

### Session 4: Hunting leakage

#### [day2#s4] Hunting leakage

*Session 4*

- Name where each kind of leakage enters a received notebook
- Find leaks with time stamps, an overlap check and feature importance
- Report the score before and after removing each leak

Course map: Day 2 of 4, session 4 of 4

#### [day2#what-leakage-is] Today you audit a notebook you did not write

*The audit*

> **Recap.** Leakage: the model trains on what it will not have in use. Nothing crashes; the only symptom is a score that is too good.

- **The received notebook.** The analyst's first model reports ROC AUC **0.998**. Your honest models are near 0.72. Which number does the director believe?

#### [day2#leak-kinds] Four doors, and you have already closed one

*Where it enters*

| Kind | In the received notebook |
| --- | --- |
| **A column from after the outcome** | `billed_sar` |
| **A future aggregate** | `patient_no_show_rate` over all rows |
| **Contamination across the split** | Random folds, `patient_code` as a feature |
| Preparation fitted on all rows | Closed by the pipeline of Lab 1.3 |

The first two are target leakage; the third is train-test contamination.

#### [day2#three-moves] Three moves find most leaks

*How to look*

- **1 · Time stamps.** When is each feature recorded? After the moment: it goes.
- **2 · Importance.** How much each feature improves the fit. One feature with most of it is a suspect: read its code.
- **3 · Overlap.** Validation rows whose entity is in training, against use.

> **One at a time, with the score before and after.**

#### [day2#leak-one-two] The loudest leak is not the largest

*Leaks 1 and 2*

| Item | Value |
| --- | --- |
| As received | 0.998 |
| Without `billed_sar` | 0.902 |
| Without the patient rate | 0.680 |

- The bill is found in a minute; 0.902 still looks excellent
- Then `patient_no_show_rate` holds 88.5% of the importance
- Removing it costs 0.222

#### [day2#leak-three] The third leak is in the split, not in a column

*Leak 3*

**89%** of validation rows have their patient in training too

- A numeric `patient_code` lets a tree learn "patient 4,117 misses"
- Patients on one side, code dropped: 0.680 becomes 0.637
- An identifier is never a feature

#### [day2#audit-note] A leakage audit note has one line per leak, and the honest rebuild

*What you hand over*

| Leak | Found with | Before | After |
| --- | --- | --- | --- |
| A column recorded after the visit: `billed_sar` | The data dictionary | 0.998 | 0.902 |
| A future aggregate: `patient_no_show_rate` | Importance, then the code | 0.902 | 0.680 |
| Repeated patients across the split | An overlap check | 0.680 | 0.637 |
| Your pipeline, history from the past only | Time-ordered folds |  | 0.723 |

> **The answer for the director:** believe 0.72, and here is the evidence.

#### [day2#check-leak] Which feature leaks?

*Checkpoint*

**Question:** When a loan is granted, a model predicts whether it will be repaid late. Which feature leaks the target?

- A. The applicant's declared monthly salary
- B. The number of reminder letters sent to the borrower
- C. The number of the applicant's earlier loans that were closed before this application
- D. The month in which the application was made

#### [day2#lab-2-4] Three planted leaks

Lab 2.4 · 25 min

Find the three planted leaks in a received pipeline with timestamps, duplicate checks and feature importance, remove each and write the audit note.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_4_leakage.ipynb)

- [ ] Run the received pipeline; write down its score (3 min)
- [ ] Time stamps: the column recorded after the visit (5 min)
- [ ] Importance: the aggregate that reads the future (7 min)
- [ ] Overlap: patients on both sides of the split (6 min)
- [ ] The leakage audit note (4 min)
- [ ] ✱ Stretch: A shuffled-target run as a sanity check

#### [day2#wrap-up] Three things to keep

*Day 2*

- **Validation chooses.** Settings are chosen on folds the fit did not see, and priced on folds the search did not see.
- **The task chooses the split.** Later: time order. New entities: grouped. Neither: random.
- **Too good is a finding.** 0.998 became 0.637 in three removals; the honest rebuild reached 0.723.

#### [day2#next] Day 3 · Metrics, errors and labels

*Next*

Where to cut the ranking, whether its probabilities mean what they say, for whom it fails, and whether the labels deserve trust.

## Day 3: Metrics, errors and labels

Scores that match the decision, probabilities that mean what they say, where the model fails, and whether the labels can be trusted

#### [day3#title] Metrics, errors and labels

*SDAIA Academy · Machine Learning Foundations and Model Evaluation*

Day 3: Scores that match the decision, probabilities that mean what they say, where the model fails, and whether the labels can be trusted

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-201

#### [day3#agenda] Metrics, errors and labels

*Today*

- **Session 1 · Metrics that match the decision**: From the four counts to class F1, curves under imbalance, a recall floor and a per-class release gate.
- **Session 2 · Calibration by bands and thresholds**: Whether a predicted 30% means 30%, band by band; how class weights break that; how costs set the threshold.
- **Session 3 · Errors by slice, and one fix**: An average hides groups: errors by clinic, age band and channel with intervals, then one change measured on every slice.
- **Session 4 · Labels you can trust**: The target is a record made by people: agreement beyond chance, the ceiling that label noise sets, and a rule that removes the ambiguity.

#### [day3#review-day2] Which split for which task?

*Review of Day 2*

**Question:** The case organisation, a private network of family clinics, opens a clinic in a new city next year. The model must rank no-show risk for patients it has never seen. Which validation tells you what to expect there?

- A. Random five-fold over all appointments
- B. Time-ordered folds, as for the daily call list
- C. Folds grouped by patient, so that no patient is on both sides
- D. The training score of the final model

#### [day3#where-we-are] From a ranking to a decision, and from an average to the people behind it

*Today*

1. **Frame and prepare** (Day 1)
2. **Models and validation** (Day 2)
3. **Metrics, errors and labels** (Day 3)
4. **Compare, adopt and report** (Day 4)

All of today runs on supplied predictions for months 17 to 20: nobody waits for a model to train.

### Session 1: Metrics that match the decision

#### [day3#s1] Metrics that match the decision

*Session 1*

- Compute precision, recall and class F1 from a confusion matrix by hand
- Read ROC and precision-recall curves and say when each misleads
- Set a threshold from a recall floor, and a release gate on per-class metrics

Course map: Day 3 of 4, session 1 of 4

#### [day3#four-counts] The four counts and the two ratios, on the desk's no-shows

*From a ranking to a list*

> **Recap.** A threshold turns a probability into a flag; flags against outcomes give four counts, the confusion matrix.

| Threshold 0.5 | Flagged | Not flagged |
| --- | --- | --- |
| No-show | **243** true positives | **1,512** false negatives |
| Came | **122** false positives | **7,111** true negatives |

- Precision 243 / 365 = **0.666**; recall 243 / 1,755 = **0.138**
- F1, their harmonic mean: 2 × 0.666 × 0.138 / 0.804 = **0.229**
- With several classes, each class gets its own F1 from its own row and column

#### [day3#threshold-trade] A lower threshold buys recall and pays in precision

*Moving the threshold*

| Threshold | Patients flagged | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| 0.15 | 44.9% | 0.311 | 0.714 | 0.433 |
| 0.30 | 15.9% | 0.458 | 0.373 | 0.411 |
| 0.50 | 4.1% | 0.666 | 0.138 | 0.229 |

> **0.5 is not a natural threshold.** With a no-show rate of 19.5%, the library default flags 4% of patients.

#### [day3#two-curves] Two curves summarise a ranking; they mislead in different ways

*Every threshold at once*

| Curve | Plots | Area here | Misleads when |
| --- | --- | --- | --- |
| **ROC curve** | Recall against the share of attending patients flagged | 0.737 (floor 0.5) | Positives are rare: a small false-alarm rate is still many calls |
| **Precision-recall curve** | Precision against recall | 0.442 (floor 0.195) | Compared across datasets: its floor is the base rate |

ROC AUC is stable when the base rate changes: use it to compare groups and months. Average precision looks at the top of the list, where the desk works.

#### [day3#decision-picks-metric] The decision picks the metric, not the other way round

*Which metric*

| The decision | The metric |
| --- | --- |
| A desk with fixed capacity calls the riskiest patients | Precision at the capacity; average precision |
| Screening: a miss is very costly, a check is cheap | Recall above a floor, then precision |
| An action is taken when the risk passes a level | Probabilities that mean what they say, then expected cost |
| Compare a model across groups or months | ROC AUC per group |

> **One ranking metric and one decision metric,** fixed before the models are compared: average precision and the saving in SAR.

#### [day3#release-gate] A recall floor and a false-alarm ceiling make a release gate

*A gate, not a score*

| Threshold | No-shows reached (recall) | Attending patients called | Gate: recall at least 40%, attending patients called at most 15% |
| --- | --- | --- | --- |
| 0.15 | 71.4% | 38% | Fails: too many needless calls |
| 0.267 | 42.5% | 13.6% | Passes |
| 0.30 | 37.3% | 10.7% | Fails: below the floor |

With several classes the gate is per class: an average can pass while one class fails.

#### [day3#capacity-point] The model's top quarter, called

*The desk's point on the curve*

| Calling the top quarter | Calls that hit | No-shows reached | Saving per 1,000 |
| --- | --- | --- | --- |
| The rule card (Day 1) | 24% | 30% | SAR -321 |
| The boosted model | 38.8% | 49.6% | SAR 1,361 |

- The top quarter: every probability from 0.225 up
- A call pays above a hit rate of 26.7%; the list reaches 38.8%: the calls now pay

#### [day3#check-metric] Compute it from the four counts

*Checkpoint*

**Question:** At 0.30 the model flags 1,429 appointments; 655 are no-shows. There are 1,755 no-shows in all. What are precision and recall?

- A. Precision 0.373, recall 0.458
- B. Precision 0.458, recall 0.373
- C. Precision 0.159, recall 0.373
- D. Precision 0.458, recall 0.091

#### [day3#lab-3-1] Three thresholds and a curve

Lab 3.1 · 25 min

Compute precision, recall and F1 at three thresholds and the area under the precision-recall curve, for two models on the same validation rows.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_1_metrics.ipynb)

- [ ] The confusion matrix at 0.5, from four counts (5 min)
- [ ] Precision, recall and F1 at three thresholds (7 min)
- [ ] The precision-recall curve and its area (6 min)
- [ ] Two models on the same curve (4 min)
- [ ] What the desk's capacity picks on the curve (3 min)
- [ ] ✱ Stretch: Precision in the daily top twenty

### Session 2: Calibration by bands and thresholds

#### [day3#s2] Calibration by bands and thresholds

*Session 2*

- Read calibration band by band of predicted probability
- Calibrate a model's probabilities on held-out rows
- Choose an operating threshold from the cost of each error

Course map: Day 3 of 4, session 2 of 4

#### [day3#what-calibration-is] Calibrated: of the patients given 30%, about 30% do not come

*A second property*

- Ranking: are no-shows above the others?
- **Calibration**: does the number itself mean what it says?
- A cost-based threshold needs the numbers to be true

- **Calibration by bands.** Sort by predicted probability, cut into ten equal bands, compare each band's mean prediction with its observed rate.

#### [day3#calibration-table] Predicted and observed, band by band

*The bands, as a table*

| Band of patients, by risk | 1 | 3 | 5 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mean predicted | 0.046 | 0.087 | 0.126 | 0.179 | 0.226 | 0.311 | 0.497 |
| Observed no-show rate | 0.036 | 0.089 | 0.164 | 0.215 | 0.234 | 0.306 | 0.544 |

Close to what happened, slightly low in the middle: mean prediction 0.179, observed 0.195. The rate rose after the training months.

#### [day3#class-weights] What does weighting the rare class change?

*A popular trick*

|  | Boosted | With class weights |
| --- | --- | --- |
| ROC AUC | 0.737 | 0.735 |
| Mean predicted probability | 0.179 | 0.457 |
| Observed no-show rate | 0.195 | 0.195 |
| Top band: predicted, observed | 0.497, 0.544 | 0.804, 0.549 |

- Class weights count each no-show more; "balanced" ones make no-shows half the world
- Same ranking; every probability inflated. Oversampling (repeating no-show rows) does the same

#### [day3#calibrate] Calibrate on one held-out block, check on the next

*The repair*

1. **1 · Train** The model, on months 1 to 16
2. **2 · Calibrate** A map from score to observed rate, on months 17 and 18
3. **3 · Check** The mapped probabilities, on months 19 and 20

The Brier score is the mean squared gap between probability and outcome.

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
- Break-even: 12 / (0.30 × 150) = 0.267; measured optimum 0.25

#### [day3#threshold-needs-calibration] The cost threshold on scores that are not probabilities

*The same threshold, the wrong numbers*

- **20%** called at 0.25 on calibrated scores: saving SAR 1,486 per 1,000
- **84%** called at 0.25 on the weighted model as trained: a loss of SAR 1,578

> **What goes wrong.** On inflated scores the cost threshold calls almost everyone, and loses money.

#### [day3#operating-note] An operating note states the cut, its cost and when to revisit it

*What the desk receives*

- **Operating note for the no-show model.** Operate at probability 0.25 on calibrated scores, calibrated on the two most recent months with outcomes. On months 19 and 20 this calls 20% of patients and saves SAR 1,486 per 1,000 appointments against calling nobody. Recalibrate monthly.

#### [day3#check-calibration] What may you still do with this model?

*Checkpoint*

**Question:** A model trained with balanced class weights: ROC AUC 0.74, mean prediction 0.46, where 19.5% of patients do not come. The desk wants to call everyone above the break-even of 0.267. What do you say?

- A. Go ahead: a ROC AUC of 0.74 shows the model is good
- B. The model is useless and must be retrained from nothing
- C. Use a threshold of 0.5 instead, since the scores are about twice too high
- D. Calibrate the scores on recent held-out months first, or cut by capacity

#### [day3#lab-3-2] Calibrate and choose a threshold

Lab 3.2 · 25 min

Draw a calibration plot, calibrate the boosted model that was trained with class weights and choose the threshold with the lowest expected cost.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_2_calibration_threshold.ipynb)

- [ ] Calibration table and plot for two models (6 min)
- [ ] Calibrate on one block, check on the next (7 min)
- [ ] Expected saving across thresholds (5 min)
- [ ] Choose the threshold; compare with break-even (4 min)
- [ ] The operating note for the desk (3 min)
- [ ] ✱ Stretch: Sigmoid against isotonic calibration

### Session 3: Errors by slice, and one fix

#### [day3#s3] Errors by slice, and one fix

*Session 3*

- Break errors down by slice with counts and an interval per slice, and check whom the data represents
- Test one change aimed at the worst slice against the unchanged model
- Report the effect of a change on every slice, not only the target

Course map: Day 3 of 4, session 3 of 4

#### [day3#average-hides] An average of 0.737 says nothing about any one clinic

*Behind the average*

> **Recap.** One overall score can hide the groups a model serves worse; report errors by group, with their counts.

- A slice is a group that matters: a clinic, a channel, an age band. Error analysis scores each one

- **At the operating point.** Threshold 0.267: 42.5% of no-shows get a call; 13.6% of attending patients a needless one. Two averages too.

#### [day3#slice-table] A slice table carries the count next to every rate

*The slice table*

| Booking channel | Rows | No-shows | No-show rate | Recall | False alarms | ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| App | 4,717 | 1,183 | 25.1% | 44.0% | 16.9% | 0.714 |
| Phone | 2,498 | 365 | 14.6% | 41.9% | 12.0% | 0.744 |
| Front desk | 1,107 | 84 | 7.6% | 33.3% | 4.5% | 0.752 |
| Referral | 666 | 123 | 18.5% | 36.6% | 15.3% | 0.680 |

> **Three columns, three questions.** Who is missed; who is bothered for nothing; where the ranking itself is weak.

#### [day3#clinic-slices] Eleven clinics between 0.71 and 0.83, and one at 0.515

*By clinic*

| Item | Value |
| --- | --- |
| C1-3 (best) | 0.825 |
| C3-1 (largest) | 0.760 |
| C3-4 | 0.714 |
| C4-2 | 0.515 |

- C4-2: 522 appointments, rate 19.7%, mean prediction 18.8%: calibrated
- The **ranking** fails: recall 15.5% against 42.5% overall

#### [day3#slice-intervals] A small slice needs an interval before it is called a failure

*Real or noise*

| Weakest slice of each family | Rows | ROC AUC | 95% interval |
| --- | --- | --- | --- |
| Clinic C4-2 | 522 | 0.515 | 0.449 to 0.576 |
| Channel: referral | 666 | 0.680 | 0.631 to 0.727 |
| Age band 0 to 17 | 1,624 | 0.708 | 0.675 to 0.739 |

Overall: 0.737. Only C4-2's whole interval lies far below the rest.

#### [day3#who-is-affected] The same threshold treats age groups differently

*Errors land on people*

| Age band | No-show rate | Recall | False alarms |
| --- | --- | --- | --- |
| 18 to 29 | 27.8% | 54.9% | 24.5% |
| 45 to 64 | 16.7% | 37.7% | 11.2% |
| 65 and over | 11.2% | 21.8% | 5.6% |

- Ranking equally good in each band (0.72 to 0.74)
- One threshold on different base rates gives different error rates

#### [day3#representative] A score is an average over the rows you hold, in their proportions

*Rows like the rows at use*

| Share of rows | Months 1-16 | 17-20 | 21-24 |
| --- | --- | --- | --- |
| Booked in the app | 42.2% | 52.5% | 54.9% |
| A patient's first appointment | 28.9% | 7.3% | 4.9% |
| Aged 65 and over | 16.1% | 16.4% | 16.9% |

The training months are not representative of use: six times more first appointments. Report slices, or weight to the mix at use.

#### [day3#two-suspects] A failing slice is a question: two suspects at C4-2

*From a slice to a hypothesis*

- **Suspect A: missing distance.** 64% of its rows have no `distance_km`, against 6% elsewhere.
- **Suspect B: the hour of the slot.** C4-2: 47.6% no-shows before 10, 7.1% at midday, 37.4% from 19 on. Elsewhere: 18% at every hour. The model was never given the hour.

> **What goes wrong.** A bigger model on the whole table. The failure is local: change one thing, then score every slice again.

#### [day3#change-b] Which suspect was the cause?

*One change at a time*

| Item | Value |
| --- | --- |
| C4-2, unchanged | 0.515 |
| A: distance filled | 0.562 |
| B: slot hour added | 0.718 |

- A stays inside C4-2's interval (0.449 to 0.576): dropped
- B: +0.203, far outside it; overall 0.737 to 0.744

#### [day3#every-slice] A fix is reported on every slice, not only its target

*Before keeping a change*

| Slice | Before | Change B | After |
| --- | --- | --- | --- |
| Clinic C4-2 | 0.515 | +0.203 | 0.718 |
| Age band 0 to 17 | 0.708 | +0.012 | 0.720 |
| Clinic C2-1 | 0.721 | -0.004 | 0.716 |
| Clinic C3-4 | 0.714 | -0.004 | 0.710 |

22 slices; the largest fall is 0.004. Saving at capacity: SAR 1,361 becomes SAR 1,536 per 1,000.

#### [day3#check-slices] Which slice do you report as a failure?

*Checkpoint*

**Question:** Overall ROC AUC: 0.737. Slice P: 40 rows, 0.61, interval 0.38 to 0.83. Slice Q: 522 rows, 0.515, interval 0.449 to 0.576. Slice R: 1,624 rows, 0.708, interval 0.675 to 0.739. What do you report?

- A. Q is a real failure; P needs more data; R is within noise of the overall score
- B. P and Q are both failures, since both are well below 0.737
- C. All three are failures: none reaches the overall score
- D. None: slices are too small to say anything

#### [day3#lab-3-3] Errors by slice, and one fix

Lab 3.3 · 25 min

Break errors down by clinic, age band and booking channel, put an interval on the weakest slices, name the worst one, then test two candidate changes one at a time and report their effect on all slices.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_3_slices.ipynb)

- [ ] A slice table for three families (6 min)
- [ ] Intervals for the weakest slices; name the worst (6 min)
- [ ] Two suspects, tested one at a time (7 min)
- [ ] The effect on every slice (4 min)
- [ ] The fix report: keep or drop each change (2 min)
- [ ] ✱ Stretch: Is the district a proxy for nationality group?

### Session 4: Labels you can trust

#### [day3#s4] Labels you can trust

*Session 4*

- Compute agreement and Cohen's kappa between two labellers by hand
- Estimate the noise ceiling that label errors put on any reported score
- Write a labelling rule and a relabelling plan for the ambiguous cases

Course map: Day 3 of 4, session 4 of 4

#### [day3#label-is-a-rule] A label is a rule someone applied, and rules are applied unevenly

*The other half of every score*

| What happened (600 audited rows) | Rows | Recorded as no-show |
| --- | --- | --- |
| Attended | 470 | 0 |
| No contact | 85 | 85 |
| Cancelled late | 32 | 16 |
| Arrived too late, rebooked | 13 | 12 |

- The two highlighted events are coded both ways
- Every score so far was measured against these labels

#### [day3#kappa] Two coders agree on 91.8% of rows: how much of that is more than chance?

*Agreement beyond chance*

| Coder A \ Coder B | Attended | No-show |
| --- | --- | --- |
| Attended | 458 | 22 |
| No-show | 27 | 93 |

- Observed: (458 + 93) / 600 = 0.918
- Chance: 0.80 × 0.808 + 0.20 × 0.192 = 0.685
- Cohen's kappa, the share of possible agreement beyond chance: (0.918 − 0.685) / (1 − 0.685) = **0.741**

#### [day3#where-coders-part] Disagreement sits in two kinds of event; a written rule removes it

*Where they part*

| Item | Value |
| --- | --- |
| Cancelled late | 75% |
| Arrived late, rebooked | 69% |
| Attended | 3% |
| No contact | 1% |

- **The written rule.** A no-show is a slot lost without two hours' notice. Same 600 rows, recoded: agreement 99.0%, kappa **0.971**.

#### [day3#noise-ceiling] Late cancellations recorded as attended: what can a perfect model score?

*What the labels allow*

| Scored against | Rows | ROC AUC, recorded | ROC AUC, adjudicated |
| --- | --- | --- | --- |
| The two desks | 100 | 0.745 | 0.702 |
| The other ten clinics | 500 | 0.746 | 0.745 |

- 17 of 600 recorded labels differ from the adjudicated event, settled from the register
- A model that knew every true event scores precision 0.869, recall 1.0 on the recorded labels: the noise ceiling

#### [day3#label-note] A label note: the rule, the relabelling and the check

*What you hand over*

- **Rule.** A slot lost without two hours' notice. Earlier cancellations leave the population.
- **Relabel.** Every row of the two desks, from the register's cancellation time. No other clinic changes.
- **Check.** A fresh sample of 50 rows per clinic, two coders: kappa at least 0.9. Retrain; report every slice again.

#### [day3#check-kappa] Compute kappa

*Checkpoint*

**Question:** Two reviewers label 200 support tickets as urgent or not. Both urgent: 30. Both not: 140. Only A urgent: 10. Only B urgent: 20. What is Cohen's kappa?

- A. 0.85
- B. 0.57
- C. 0.65
- D. 0.20

#### [day3#lab-3-4] Labels you can trust

Lab 3.4 · 25 min

Measure how far two coders agree on 600 relabelled appointments, find the events they disagree on, estimate the noise ceiling on every reported score and write the label note.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_4_label_quality.ipynb)

- [ ] The events behind the labels (4 min)
- [ ] Agreement and Cohen's kappa by hand (6 min)
- [ ] Where the coders part; the written guideline (4 min)
- [ ] The noise ceiling: what a perfect model would score (6 min)
- [ ] The label note: guideline, relabelling, re-check (5 min)
- [ ] ✱ Stretch: How many audit rows would a kappa of 0.8 need?

#### [day3#wrap-up] Three things to keep

*Day 3*

- **The decision picks the metric.** Four counts, a gate, one threshold. At capacity, 38.8% of calls hit; on calibrated scores the cost-based cut saves SAR 1,486 per 1,000.
- **Averages hide groups.** 0.737 overall, 0.515 at one clinic. The obvious cause was wrong; one missing column was right, checked on every slice.
- **Labels are measured too.** Kappa 0.74 became 0.97 with a written rule; two desks cap what an honest model can show.

#### [day3#next] Day 4 · Compare, adopt and report

*Next*

Is the boosted model with the hour really better, would a tool or a vendor do better, and how is a new model tried in use without fooling ourselves?

- Keep `artifacts/`: the fix report and the label note go into the model's documentation
- Read the three capstone briefs in `labs/capstone/README.md`; you choose one tomorrow

## Day 4: Compare, adopt and report

A difference with an interval, challengers on equal terms, a comparison in use, and results anyone can re-run

#### [day4#title] Compare, adopt and report

*SDAIA Academy · Machine Learning Foundations and Model Evaluation*

Day 4: A difference with an interval, challengers on equal terms, a comparison in use, and results anyone can re-run

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-201

#### [day4#agenda] Compare, adopt and report

*Today*

- **Session 1 · Is the challenger better**: Two models, the same rows: the difference, its interval, and the smallest difference worth acting on.
- **Session 2 · Automated and pretrained challengers**: A tool and a vendor's pretrained model as challengers: same rows, features and metric, and every claim checked on your data.
- **Session 3 · Champion and challenger in use**: Once a model acts, comparisons mislead: self-selected pilots, outcomes changed by calls. A mirrored run, a hold-back and a review of disagreements.
- **Session 4 · Reproduce, review and a model card**: Script, seed, lock file and clean clone; a notebook review in order; a model card per version.

#### [day4#review-day3] Where does the threshold come from?

*Review of Day 3*

**Question:** A call costs SAR 12 and rescues a SAR 150 slot three times in ten when it reaches a would-be no-show. Above which probability does a call pay, and what must be true of the scores?

- A. Above 0.5; nothing else is needed
- B. Above 0.08; the scores must rank well
- C. Above 0.267; the scores must rank well
- D. Above 0.267; the scores must be calibrated probabilities

#### [day4#where-we-are] From "it scored higher" to "it is better, by this much, and here is how to check"

*Today*

1. **Frame and prepare** (Day 1)
2. **Models and validation** (Day 2)
3. **Metrics, errors and labels** (Day 3)
4. **Compare, adopt and report** (Day 4)

The test months, 21 to 24, are opened once today, in the last lab, after every choice is made.

### Session 1: Is the challenger better

#### [day4#s1] Is the challenger better

*Session 1*

- Compute paired differences between two models on the same validation rows
- Put a bootstrap interval on a difference
- Judge a difference against a stated minimum effect

Course map: Day 4 of 4, session 1 of 4

#### [day4#two-means] Two means and their spreads say almost nothing about the difference

*The naive comparison*

The model to beat is the baseline; the new candidate is the challenger.

| Model, five time-ordered folds | Mean average precision | Spread over folds |
| --- | --- | --- |
| Baseline: logistic regression | 0.386 | 0.057 |
| Challenger: boosted trees | 0.398 | 0.059 |

0.012 between two models whose scores each vary by 0.057: indistinguishable? No: both met the same folds.

#### [day4#paired] On the same rows, compare the differences, not the scores

*Pair them*

| Fold | Baseline | Challenger | Difference |
| --- | --- | --- | --- |
| 1 | 0.326 | 0.338 | +0.012 |
| 2 | 0.333 | 0.338 | +0.005 |
| 3 | 0.385 | 0.409 | +0.024 |
| 4 | 0.430 | 0.438 | +0.009 |
| 5 | 0.454 | 0.467 | +0.013 |

- Ahead in 5 of 5 folds
- Spread of the **difference**: 0.007, eight times smaller

#### [day4#bootstrap] A bootstrap asks: with other patients, how different could this have been?

*How sure*

1. **1 · Resample** Draw the validation rows again, with replacement, inside each fold
2. **2 · Rescore both** Both models on the same drawn rows; keep the difference
3. **3 · Repeat** 400 times; the middle 95% is the interval

No model is refitted. It works for any score: average precision, SAR, a recall.

#### [day4#two-intervals] Is the difference real, in ranking and in riyals?

*The result*

| Challenger minus baseline | Difference | 95% interval |
| --- | --- | --- |
| Average precision, mean of folds | +0.0124 | +0.0059 to +0.0198 |
| Saving per 1,000 appointments, top quarter called | SAR +116 | SAR +46 to +201 |

Neither interval contains zero: the difference is real. The one in SAR is the one a manager can use.

#### [day4#minimum-effect] A line drawn in advance turns an interval into one of three verdicts

*Better by enough?*

The minimum effect: the smallest gain worth a change of model, set by the owner before the comparison.

- **Adopt.** The whole interval is above the minimum.
- **Undecided.** The interval contains the minimum.
- **Keep the baseline.** The whole interval is below it.

> **The no-show model.** The owner's minimum is SAR 150 per 1,000. The interval, +46 to +201, contains it: **undecided**.

#### [day4#memo] The comparison memo fits on one page

*What you hand over*

| Section | What it says for the no-show model |
| --- | --- |
| **Question** | Does the challenger beat the baseline by at least SAR 150 per 1,000? |
| **Method** | Same features, same 21,351 rows of five folds; paired bootstrap, 400 resamples, random seed 201 |
| **Result and verdict** | SAR +116, interval +46 to +201: better; undecided against the minimum |
| **Limits** | Rows of one patient resampled independently; one comparison planned and run |

> **What goes wrong.** Ten comparisons run, the clearest one reported. Say how many were run.

#### [day4#check-interval] Which verdict do you report?

*Checkpoint*

**Question:** A challenger saves SAR 90 more per 1,000 than the baseline, 95% interval SAR +60 to +120. The owner's minimum effect is SAR 150. What do you report?

- A. The challenger is better, and not by enough: keep the baseline
- B. Adopt the challenger: the interval does not contain zero
- C. Undecided: collect more data
- D. There is no difference between the two models

#### [day4#lab-4-1] A paired bootstrap

Lab 4.1 · 25 min

Run a paired bootstrap over validation folds, report the difference between challenger and baseline with a 95% interval and judge it against the clinic's minimum effect.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_1_paired_bootstrap.ipynb)

- [ ] Fold scores of both models and their differences (5 min)
- [ ] Paired bootstrap of the ranking difference (7 min)
- [ ] The same for the saving in SAR (5 min)
- [ ] Against the minimum effect: the verdict (4 min)
- [ ] The one-page comparison memo (4 min)
- [ ] ✱ Stretch: Resample patients in place of rows

### Session 2: Automated and pretrained challengers

#### [day4#s2] Automated and pretrained challengers

*Session 2*

- Run an automated challenger and score it on the champion's rows, features, metric and budget
- Explain why a tool's own validation score can differ from the score on future months
- Check a vendor's performance claim on the clinic's own months before adoption

Course map: Day 4 of 4, session 2 of 4

#### [day4#two-challengers] A tool's leaderboard and a vendor's brochure are claims, not comparisons

*Challengers you did not build*

- **An automated tool.** Tries model families and settings, ranks them on its own holdout, blends the best. Lab 4.2 uses a readable stand-in.
- **A pretrained model.** Trained elsewhere, on other people: a vendor's score or a pretrained tabular model, with a figure from its own data.

> **Equal terms.** Same training months, same features, same validation rows, same metric, a paired interval.

#### [day4#own-score] The tool's own score answers a question nobody at the clinic asked

*The tool's leaderboard*

| Candidate | Own score |
| --- | --- |
| Boosted, 15 leaves | 0.363 |
| Blend of the best three | 0.362 |
| Random forest | 0.345 |
| Logistic, C = 0.1 | 0.334 |

- Own score: a random fifth of months 1 to 16, mixed across time and patients
- The champion, the model in use, scores 0.447 on months 17 to 20: other rows, other base rate

#### [day4#equal-terms] The blend and the champion on the same rows

*On equal terms*

| Months 17 to 20, same features | Average precision |
| --- | --- |
| Champion: boosted trees with the slot hour | 0.4465 |
| Automated blend | 0.4531 |
| Difference, 95% paired interval | +0.0066 (+0.0015 to +0.0118) |

Real, and small: about half the gain of Lab 4.1, which did not clear SAR 150; three models to run and explain against one.

#### [day4#vendor-claim] The brochure says 0.85; on the clinic's months the vendor scores 0.60

*The vendor's figure*

| Months 17 to 20 | Vendor | Champion |
| --- | --- | --- |
| ROC AUC | 0.603 | 0.744 |
| Average precision | 0.253 | 0.447 |
| Mean score (rate 0.195) | 0.185 | 0.178 |

- Trained elsewhere; sees only the booking, no patient history
- A claim on someone else's rows is a hypothesis about yours

#### [day4#check-challenger] The vendor beats the champion on your rows. Now what?

*Checkpoint*

**Question:** A vendor's pretrained model claims ROC AUC 0.88. Scored on your last four months it reaches 0.79; your champion reaches 0.76 on the same rows, paired interval of the difference +0.01 to +0.05. What next?

- A. Adopt it now: it beats the champion on your own rows
- B. Reject it: it falls well short of its own claim
- C. Check its calibration, slices and serving inputs on your rows, then weigh the gain against the minimum effect
- D. Ask the vendor for its validation folds and decide on those

#### [day4#lab-4-2] Challengers from a tool and a vendor

Lab 4.2 · 25 min

Run a stand-in automated tool with its defaults, score its blend on the champion's months with a paired interval, check a vendor's claim on the clinic's own months and write the challenger note.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_2_challenger.ipynb)

- [ ] The automated challenger with its defaults (5 min)
- [ ] The same rows, features and metric as the champion (6 min)
- [ ] A paired interval for the difference (4 min)
- [ ] A vendor's claim, checked on your months (6 min)
- [ ] The challenger note (4 min)
- [ ] ✱ Stretch: Give the tool the same budget as the champion's search

### Session 3: Champion and challenger in use

#### [day4#s3] Champion and challenger in use

*Session 3*

- Explain why a pilot in self-selected units cannot separate the model from the unit
- Compare two models in a mirrored run on the same rows, with a hold-back group when decisions change outcomes
- Review the rows on which two models disagree

Course map: Day 4 of 4, session 3 of 4

#### [day4#pilot-trap] A pilot in volunteer clinics compares clinics as much as models

*After the comparison, use*

| Months 19 and 20 | No-show rate | Saving per 1,000 |
| --- | --- | --- |
| Challenger, three volunteer clinics | 0.160 | SAR 1,378 |
| Champion, the other nine | 0.208 | SAR 1,536 |

The pilot's verdict: the challenger loses SAR 159. The volunteers simply have fewer slots to rescue.

#### [day4#mirrored] Mirrored: both models score every appointment, only one acts

*The design that survives*

1. **1 · Score** Both models, every appointment
2. **2 · Act** The champion's list goes to the desk
3. **3 · Record** The challenger's list is kept, not used

| Same 4,628 rows | Champion | Challenger | Difference, 95% interval |
| --- | --- | --- | --- |
| Saving per 1,000 | SAR 1,444 | SAR 1,648 | +204 (+10 to +389) |

#### [day4#disagreements] Both models call 966 of the same patients; 382 rows decide

*Where the verdict lives*

| Called by | Appointments | No-show rate |
| --- | --- | --- |
| Champion only | 191 | 0.22 |
| Challenger only | 191 | 0.33 |

- Break-even: 0.267
- The challenger's own calls pay; the champion's do not

#### [day4#hold-back] The champion is judged on outcomes its own calls changed

*Calls change outcomes*

| Challenger minus champion, per 1,000 | Difference |
| --- | --- |
| Before any call (the truth here) | SAR +204 |
| On all recorded outcomes, after the champion's calls | SAR +321 |
| On a random 10% hold-back that got no calls (437 rows) | SAR +103 |

A random hold-back keeps untouched outcomes. Its price: no calls for 10% of patients, and a wide interval.

#### [day4#check-mirrored] Where does this pilot go wrong?

*Checkpoint*

**Question:** A new credit model runs in four branches whose managers asked for it; the others keep the old model. After a month the four show 12% fewer missed payments. What is the main problem?

- A. A month is too short: run the same pilot for a year
- B. Nothing: 12% is well above any minimum effect
- C. The new model should first be retrained on the four branches
- D. The branches chose themselves, so the gap mixes branches and models

#### [day4#lab-4-3] Champion and challenger in use

Lab 4.3 · 25 min

Compare the two models through a volunteer pilot and through a mirrored run on the same appointments, read the rows they disagree on, see how calls bend outcomes and write the comparison note.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_3_mirrored.ipynb)

- [ ] A pilot in volunteer clinics (5 min)
- [ ] Mirrored: both models on the same rows (6 min)
- [ ] The rows where they disagree (5 min)
- [ ] Calls change outcomes: a random hold-back group (5 min)
- [ ] The comparison note (4 min)
- [ ] ✱ Stretch: A blind review of disagreement rows

### Session 4: Reproduce, review and a model card

#### [day4#s4] Reproduce, review and a model card

*Session 4*

- Re-run an experiment from a clean clone with a recorded seed and environment, and open the untouched test set once
- Review someone else's notebook in a fixed order: rows, split, preparation, tuning, metric
- Write a model card per version that states use, limits, changes and who is harmed by each error

Course map: Day 4 of 4, session 4 of 4

#### [day4#what-a-result-is] A result that cannot be re-run is an anecdote

*The last habit*

| A result is four things kept together | For the no-show model |
| --- | --- |
| A script | `reproduce.py`: from the raw export to the table |
| A seed | 201, passed to everything random |
| A locked environment | `uv.lock`: 112 packages, exact versions |
| A clean clone | Proof that nothing lives only on your laptop |

#### [day4#seed-and-lock] Fix the randomness and the versions, and say which you fixed

*Two reasons a result moves*

- **The seed.** One value, set in one place, passed to every sampler and the bootstrap. Two runs then agree to the last digit.
- **The lock file.** It lists the exact version of every package; `uv sync --locked` installs the versions in `uv.lock`. A library release can move a result with no change to your code.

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

#### [day4#review-notebook] Review in the order the data flows: each stage can spoil the next

*Someone else's notebook*

| Stage | The question | In the notebook of Lab 4.4 |
| --- | --- | --- |
| **1 · Rows** | Rows and columns that exist at the moment? | Same-day bookings; `billed_sar` |
| **2 · Split** | Like the rows at use? | Random |
| **3 · Preparation** | Learnt from training rows only? | Scaler and synthetic oversampling (SMOTE) before the split |
| **4 · Tuning** | Chosen on rows that do not report? | Grid chosen on the test rows |
| **5 · Metric** | Answers the decision? | Accuracy 0.94 on 50/50 rows |

#### [day4#test-once] Opened once, after every choice: months 21 to 24

*The test months*

| Method | Folds: average precision (spread) | Test: average precision | Test: ROC AUC | Test: saving per 1,000 |
| --- | --- | --- | --- | --- |
| Rule: channel and lead time | 0.220 (0.027) | 0.264 | 0.597 | SAR 97 |
| Logistic regression | 0.386 (0.057) | 0.477 | 0.745 | SAR 1,975 |
| Boosted trees | 0.398 (0.059) | 0.500 | 0.762 | SAR 2,134 |

Same order as the folds. Higher scores: the base rate is 0.213 and the histories are longer.

#### [day4#model-card] A model card per version says what it is for, and what changed

*What travels with each version*

| Section | For the no-show model |
| --- | --- |
| **Version** | noshow-2: boosted trees with the slot hour, seed 201, months 1 to 20 |
| **Changes from noshow-1** | Slot hour added after Lab 3.3; open: the label note, the challenger notes |
| **Intended use** | Rank tomorrow's booked appointments for the reminder-call desk |
| **Not for** | Refusing, delaying or overbooking; any decision about care; same-day bookings |
| **Where it is weaker** | New patients; referrals; after a change such as month 15 |

#### [day4#who-is-harmed] Each error has someone on the other end

*Two errors, two groups of people*

- **Missed no-show.** The slot stays empty; a patient on the waiting list loses an appointment. Patients of a clinic where the model ranks badly carry more of this.
- **Needless call.** A patient who was coming is interrupted and may feel distrusted. Groups flagged more often get more of these calls.

#### [day4#handover] Preparation and model leave as one file

*The hand-over*

```python
# file: Lab 4.4
joblib.dump(pipe, "artifacts/noshow.joblib")     # preparation and model together
model = joblib.load("artifacts/noshow.joblib")   # 287 KB
model.predict_proba(tomorrow)[:, 1]              # raw rows in, probabilities out
```

No second copy of the imputation to drift. Load only files you produced: loading one runs the code inside it.

#### [day4#check-reproduce] Why does the reviewer get other numbers?

*Checkpoint*

**Question:** A reviewer clones your repository, runs your script with your seed and gets 0.391 where your README says 0.398. Your own two runs agree exactly. What do you check first?

- A. Whether the reviewer installed from the lock file, and whether every input is in the repository
- B. The seed: randomness explains a difference of this size
- C. Nothing: change the README to 0.391
- D. The model: boosted trees are unstable

#### [day4#lab-4-4] Reproduce, review, model card

Lab 4.4 · 25 min

Check the environment against the lock file, re-run from a clean clone, review a received notebook in order, open the test set once and write the model card of this version, then choose the capstone dataset.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_4_reproduce_model_card.ipynb)

- [ ] The environment against the lock file (3 min)
- [ ] Run twice, then from a clean clone (5 min)
- [ ] Review a received notebook in order (5 min)
- [ ] Open the test set once; the model card of this version (9 min)
- [ ] Choose the capstone dataset (3 min)
- [ ] ✱ Stretch: Change the seed: how far do the numbers move?

#### [day4#wrap-up] Three things to keep

*Day 4*

- **A difference has an interval.** SAR +116, from +46 to +201, against a minimum of 150: better, and undecided.
- **Every challenger on equal terms.** A tool's board and a vendor's 0.85 are claims. In use: mirrored, with a random hold-back.
- **A result can be re-run.** A script, a seed, a lock file, a clean clone; a card per version that says what the model is not for.

#### [day4#capstone-brief] Your project: built and evaluated as you would ship it

*Day 5*

| Dataset | Question |
| --- | --- |
| A gym chain | Which memberships will not be renewed? |
| A vehicle inspection operator | Which booked vehicles will fail? |
| A training institute | Which enrolments will be dropped? |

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
| A gym chain | Which memberships will not be renewed? |
| A vehicle inspection operator | Which booked vehicles will fail? |
| A training institute | Which enrolments will be dropped? |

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
- **On the Data Science path, DS-305 and DS-304:** validating a model you did not build, and forecasting a series in time

#### [capstone#thanks] Thank you

*SDAIA Academy*

Machine Learning Foundations and Model Evaluation
