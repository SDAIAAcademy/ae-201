---
course: "Machine Learning Foundations and Model Evaluation"
code: "AE-201"
version: "2027.5.0"
deck: "day2"
day: 2
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-201/slides/day2.html"
---

# Machine Learning Foundations and Model Evaluation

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
