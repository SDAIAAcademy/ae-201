---
course: "Machine Learning Foundations and Model Evaluation"
code: "AE-201"
version: "2027.4.0"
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

- **Session 1 · Frame the decision, then the task**: Target, unit and moment of prediction; the columns that exist then; the kind of task the decision needs.
- **Session 2 · Baselines before models**: Why a model needs a number to beat: the majority class, a rule on a card, and scores that suit a rare outcome.
- **Session 3 · Features in a pipeline**: Checks for invalid and missing values, then imputing, encoding nominal and ordered categories, and scaling in one object fitted on training rows only.
- **Session 4 · Time, history and one implementation**: Calendar and history features that never read the future, computed by one implementation in training and in serving.

#### [day1#four-days] Four days from a desk's question to a result anyone can re-run

*The course*

1. **Frame and prepare**: Decision, task type, baseline, pipeline, history (Day 1)
2. **Models and validation**: Linear, boosted, honest search, schemes, leaks (Day 2)
3. **Metrics, errors and labels**: Curves, calibration, slices, label agreement (Day 3)
4. **Compare, adopt and report**: Intervals, challengers, use, model card (Day 4)

Day 5 is yours: a prediction project on another dataset, defended live.

#### [day1#case-clinic-network] A private network of family clinics wants to know whom to remind

*The case study*

- **The network.** A fictional network of 12 family clinics in four cities. 60,000 synthetic appointments over 24 months.
- **The problem.** One appointment in six is missed without notice. The reminder desk can call about a quarter of tomorrow's patients.
- **The model.** The no-show model ranks tomorrow's appointments by risk. You build it and defend its numbers.

> **Synthetic, and treated as sensitive.** No row describes a real person; every lab handles the data as health data.

### Session 1: Frame the decision, then the task

#### [day1#s1] Frame the decision, then the task

*Session 1*

- State the target, the unit and the moment of a prediction from the decision it serves
- Separate the columns known at the moment of prediction from those recorded later, and justify the ones kept
- Choose classification, regression or ranking from what the decision needs, and compute MAE and MAPE by hand

#### [day1#decision-first] A prediction is worth what the decision it changes is worth

*Start at the end*

1. **1 · The decision** Whom does the desk call this evening?
2. **2 · The prediction** How likely is each patient not to come?
3. **3 · The data** What is known about each appointment this evening?

> **What goes wrong.** Teams start at step 3 and predict a column. The model answers a question nobody asked.

#### [day1#target-unit-moment] Three lines fix the task before any code

*The framing*

- **Target.** `no_show`: 1 when the patient did not come and did not cancel.
- **Unit.** One appointment, not one patient: the same patient is safe on Sunday and a risk on Thursday.
- **Moment.** The evening before, when the call list is built. Everything the model reads must exist by then.

Change any of the three and you have a different project.

#### [day1#known-at-the-moment] Every column starts to exist at some time

*The moment decides the columns*

| Recorded | Columns in the export | The evening before |
| --- | --- | --- |
| At registration | `age`, `district`, `insurer`, `distance_km`, … | known |
| At booking | `clinic`, `service`, `booking_channel`, `booked_at`, … | known |
| After the appointment | `no_show`, `billed_sar`, `waiting_minutes` | does not exist yet |

> **The bill is the answer, written a day late.** A model given `billed_sar` scores near 100% on old data: **target leakage**.

#### [day1#population] A fifth of the export cannot be scored the evening before

*Which rows*

| Item | Value |
| --- | --- |
| All 60,000 | 16.4% |
| Booked ahead: 48,359 | 18.0% |
| Same day: 11,641 | 9.8% |

- Same-day bookings allow no call the evening before
- They leave this model's **population**
- The rate of the rows you score is 18.0%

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
- `district` stays, and is checked on Day 3 as a possible proxy

- **Who decides.** The engineer proposes a reason per column. The data protection officer signs.

#### [day1#task-choice] The decision says what to predict: a class, a number or an order

*Which kind of task*

| The decision needs | Task | A question at the clinics |
| --- | --- | --- |
| A yes or no per row | Classification | Send an automatic text to this patient? |
| A number per row | Regression | How many minutes will this patient wait? |
| An order, under a capacity | Ranking | Whom does the desk call first, with 200 calls? |
| Groups, with no outcome column | Clustering (no label) | Which patients behave alike? |

The no-show model predicts a class and is used as a ranking: the desk calls a quarter.

#### [day1#mae-mape] For a number, MAE answers in minutes and MAPE in percent

*Errors in the unit of the decision*

| Appointment | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Actual wait, minutes | 12 | 25 | 3 | 40 | 18 |
| Miss against the clinic's median, 19 | 7 | 6 | 16 | 21 | 1 |
| Miss as a share of actual | 58% | 24% | 533% | 53% | 6% |

MAE = 51 / 5 = 10.2 minutes. MAPE = 135%, or 35% without appointment 3.

#### [day1#check-framing] Which framing serves the desk?

*Checkpoint*

**Question:** The desk builds tomorrow's call list each evening and can call a quarter of the patients. Which framing fits?

- A. One row per patient: will this patient miss any appointment this year?
- B. One row per appointment, at check-in: has the patient arrived?
- C. One row per appointment, the evening before: will the patient not come?
- D. One row per clinic day: how many patients will not come?

#### [day1#lab-1-1] Frame the no-show task

Lab 1.1 · 25 min

Write the target, unit and prediction time, mark the columns known then, decide which the clinic can justify, then name four task types and compute MAE and MAPE by hand.

[D1_1_frame.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_1_frame.ipynb)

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

#### [day1#majority-trap] "Everyone comes" is right four times in five and finds nobody

*Before any model: a baseline*

- **80.5%** accuracy of predicting "comes" for every appointment of months 17 to 20
- **0%** of no-shows found: the desk gets an empty list

> **What goes wrong.** Accuracy rewards the common class: the wrong yardstick when the decision is about the rare one.

#### [day1#holdout-in-time] Hold out the latest months: the model will be used on later ones

*Where the holdout comes from*

| Item | Value |
| --- | --- |
| Months 1 to 16: 29,431 rows | 16.5% |
| Months 17 to 20: 8,988 rows | 19.5% |

- The no-show rate rose between the blocks; a random split would hide it
- Months 21 to 24 are the **test set**: closed until Lab 4.4

#### [day1#rule-card] A card with fifteen rates is already a ranking

*A rule baseline*

| No-show rate in months 1 to 16, % | 1-2 days ahead | 3-7 | 8-14 | 15 or more |
| --- | --- | --- | --- | --- |
| App | 13.2 | 16.0 | 17.7 | 30.5 |
| Phone | 14.5 | 17.0 | 18.1 | 21.0 |
| Front desk | 6.7 | 14.3 | 14.8 | none |
| Referral | 14.2 | 13.4 | 17.0 | 18.1 |

Each appointment gets its cell's rate: no model, and a supervisor can read it.

#### [day1#ranking-scores] Two ranking scores, two different floors

*Scoring a ranking*

| Score | Question it answers | Floor (random order) |
| --- | --- | --- |
| ROC AUC | How often is a no-show ranked above a patient who came? | 0.50 |
| Average precision | How pure is the top of the list, at every depth? | the base rate: 0.195 here |

> **Read a score next to its floor.** An average precision of 0.23 is weak at a base rate of 0.195, strong at 0.02.

#### [day1#capacity-and-saving] The card ranks better than chance, and its calls still lose money

*Scoring a decision*

| Call list for months 17 to 20 | Average precision | No-shows reached | Calls that hit | Saving per 1,000 |
| --- | --- | --- | --- | --- |
| Call nobody | 0.195 | 0% |  | SAR 0 |
| A random quarter | 0.203 | 26% | 20% | SAR -707 |
| The card's top quarter | 0.232 | 30% | 24% | SAR -321 |

> **The bar for the no-show model.** A call pays above a 26.7% hit rate; the card reaches 24%.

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

- Run data checks for invalid values and missing values, and test whether missingness carries information
- Assemble imputation with indicator flags, encoding for nominal and ordered categories that accepts unseen ones, and scaling into one pipeline
- Run the pipeline inside cross-validation and pass a leakage test

#### [day1#checks-first] Five minutes of checks save a week of wrong models

*Before training*

| Check | In the appointments | What you do |
| --- | --- | --- |
| Impossible values | 45 ages above 110 | Turn into missing; tell the owner of the form |
| Negative durations, repeated identifiers | 0 and 0 | Nothing; keep the checks |
| Missing shares | distance 9.9%, age 5.7%, insurer 4.2%, district 2.2% | Impute inside the pipeline |
| Number of categories | district 216, doctor 132, insurer 37 | Group rare values |

#### [day1#missing-not-random] Values are rarely missing at random

*Missing values*

| Item | Value |
| --- | --- |
| Eleven clinics | 5% to 8% |
| C4-2 | 63% |

- Share of rows without `distance_km`, by clinic
- One clinic's registration form does not ask for the address
- "Missing" there means "patient of C4-2", not "unknown"

#### [day1#missing-flag-decision] Compare the outcome where a value is missing with where it is present

*Is the gap a signal?*

| Column, share missing | No-show if present | If missing | Gap, 95% interval |
| --- | --- | --- | --- |
| `last_hba1c` 28.6%: no test in a year | 0.167 | 0.346 | +0.16 to +0.20 |
| `weight_kg` 15.6%: scale skipped | 0.219 | 0.217 | -0.02 to +0.02 |

A flag earns its column when the gap carries the outcome and its cause persists at the moment of prediction.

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

#### [day1#ordered-categories] Integer codes suit a category with a real order, given in that order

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

Logistic regression, booking columns: mean 0.262, spread 0.029.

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

### Session 4: Time, history and one implementation

#### [day1#s4] Time, history and one implementation

*Session 4*

- Derive calendar features from two time stamps
- Compute history features from earlier rows only and prove with a time-travel test that they do not read the future
- Detect train-serve skew with a parity test between two implementations of a feature

#### [day1#calendar-features] A time stamp is several features, all known at booking

*From two time stamps*

| Feature | From | Why it may matter |
| --- | --- | --- |
| `lead_days` | appointment date minus booking date | Old bookings are forgotten |
| `weekday` | day of the appointment | Weekends differ |
| `hour` | slot of the appointment | Early and late slots differ |

> **A model cannot read a date.** You decide what it becomes.

#### [day1#history-idea] What a patient did before is the strongest signal you have

*The patient's past*

- **`prior_visits`.** Appointments before this one.
- **`prior_no_show_rate`.** The share of those missed, smoothed.
- **`days_since_last`.** Missing for a first visit.

**History** features aggregate earlier rows of the same patient.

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

> **The tempting line fails it.** The honest version passes on all three features.

#### [day1#history-gain] Three history columns lift every fold

*What the features are worth*

| Item | Value |
| --- | --- |
| Booking columns only | 0.262 |
| With history | 0.386 |

- Mean average precision, five folds, same model
- 24% of rows are first appointments: no history

#### [day1#train-serve-skew] Two correct implementations of one feature are one bug

*Training and serving*

| The booking app sends | Rows that differ | Average precision | Above break-even |
| --- | --- | --- | --- |
| Training code for both inputs |  | 0.439 | 17% |
| `lead_days` as whole 24-hour periods | 48% | 0.438 | 17% |
| `prior_no_show_rate` as a percentage | 100% | 0.247 | 100% |

> **Train-serve skew.** One implementation, called by training and serving; a parity test on real requests before release and every month.

#### [day1#check-history] Which feature can the model use the evening before?

*Checkpoint*

**Question:** Four candidate features for an appointment on 14 May. Which one exists when the call list is made on 13 May?

- A. The patient's no-show rate over all appointments in the export
- B. The patient's no-show rate over appointments before 13 May
- C. The share of the clinic's patients who missed their slot on 14 May
- D. Whether the patient missed the follow-up visit booked for June

#### [day1#lab-1-4] Three history features and a parity test

Lab 1.4 · 25 min

Add three history features computed only from past appointments, pass the provided time-travel test, measure what the features are worth, then find the train-serve skew between two implementations of one feature.

[D1_4_history.ipynb](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_4_history.ipynb)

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
- **Tests, not promises.** A leakage test, a time-travel test and a parity test.

#### [day1#next] Day 2 · Models and validation

*Next*

A linear and a boosted model on today's features, an honest search, and the question behind every score: how you split.

- Read the five task descriptions in `data/validation_tasks.json`
