---
course: "Machine Learning Foundations and Model Evaluation"
code: "AE-201"
version: "2027.5.0"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-201/slides/day3.html"
---

# Machine Learning Foundations and Model Evaluation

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
