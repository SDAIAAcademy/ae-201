---
course: "Machine Learning Foundations and Model Evaluation"
code: "AE-201"
version: "2027.2.0"
deck: "day2"
day: 2
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-201/slides/day2.html"
---

# Machine Learning Foundations and Model Evaluation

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
