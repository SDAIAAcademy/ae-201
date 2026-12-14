---
course: "Machine Learning Foundations and Model Evaluation"
code: "AE-201"
version: "2027.2.0"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-201/slides/day3.html"
---

# Machine Learning Foundations and Model Evaluation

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
