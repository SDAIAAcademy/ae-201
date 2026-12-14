---
course: "Machine Learning Foundations and Model Evaluation"
code: "AE-201"
version: "2027.2.0"
deck: "day4"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-201/slides/day4.html"
---

# Machine Learning Foundations and Model Evaluation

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
