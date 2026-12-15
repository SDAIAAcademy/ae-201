---
course: "Machine Learning Foundations and Model Evaluation"
code: "AE-201"
version: "2027.5.0"
deck: "day4"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-201/slides/day4.html"
---

# Machine Learning Foundations and Model Evaluation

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
