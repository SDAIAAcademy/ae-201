# AE-201 labs: trainer's key

Expected results of the solution notebooks in full mode (`AE201_QUICK=0`), with the locked environment and seed 201. In quick mode the patterns hold and the numbers differ. Every solution notebook was run from its source with `AE201_STRICT=1`, so each self-check passed.

## What is planted in the appointments

| Planted | Where | Found in |
|---|---|---|
| Post-visit columns `billed_sar`, `waiting_minutes` | Recorded after the appointment; `billed_sar` is zero for 97% of no-shows | Labs 1.1 and 2.4 |
| Same-day bookings (19.4% of rows) | Cannot be scored the evening before; leave the population | Lab 1.1 |
| 45 impossible ages (above 110) | Turned into missing | Lab 1.3 |
| Distance missing for 63% of TAF-2 rows (5% to 8% elsewhere) | Missing not at random | Labs 1.3 and 3.4 |
| The app channel's effect reverses in month 15 | Short-notice app bookings become risky | Lab 2.3 |
| At TAF-2 the outcome depends on the slot hour (before 10 and from 19 on) | `hour` is deliberately not in `U.NUMERIC` | Labs 3.3 and 3.4 |
| The received notebook's three leaks | `billed_sar`; `patient_no_show_rate` over all rows; random folds with `patient_code` as a feature | Lab 2.4 |

## Day 1

| Lab | Expected |
|---|---|
| 1.1 | No-show rate 16.4% of all rows, 18.0% of the 48,359 scorable rows, 9.8% same-day. `billed_sar` is zero for 97.0% of no-shows and 2.0% of attended visits. Left out for minimisation: `nationality_group`, `sex`; `patient_id` is a key, never a feature. |
| 1.2 | Months 1 to 16: 29,431 rows, rate 16.5%; months 17 to 20: 8,988 rows, rate 19.5%. Majority baseline: accuracy 80.5%, recall 0. Random quarter: saving SAR -707 per 1,000. Rule card: average precision 0.232, ROC AUC 0.564, recall 30.5%, precision 23.8%, saving SAR -321. |
| 1.3 | Missing: distance 9.9%, age 5.7%, insurer 4.2%, district 2.2%. The shortcut fails the leakage test (largest change 0.455); the pipeline passes (0.000000). 90 prepared columns in fold 1. Fold average precision 0.247, 0.224, 0.257, 0.279, 0.300; mean 0.262, spread 0.029. |
| 1.4 | The tempting line fails the time-travel test; the past-only version passes on all three features. Mean average precision 0.262 becomes 0.386; gain per fold from 0.079 to 0.154. 24% of rows are first appointments. |

## Day 2

| Lab | Expected |
|---|---|
| 2.1 | At `C = 0.1`: training 0.352, months 17 to 20 0.439. Log loss over folds by `C`: 0.4418 (0.0001), 0.4201 (0.001), 0.4169 (0.01), 0.4184 (0.1), 0.4200 (10). Coefficients kept by L1 of 253: 2, 13, 55. Chosen by the tolerance rule: `C = 0.01`. |
| 2.2 | One tree 1.000 and 0.222; forest 0.674 and 0.441; boosted by trees (validation): 0.437, 0.441, 0.446, 0.442, 0.437, 0.426. Folds, mean (spread): rule 0.220 (0.027), logistic 0.386 (0.057), boosted 0.393 (0.057). `prior_no_show_rate` first in both importances. |
| 2.3 | ROC AUC: random 0.666, grouped 0.634, time-ordered 0.650 (latest fold 0.635). Overlap: random 84%, grouped 0%, time-ordered 79%. Months 17 to 20: 0.660; returning 0.667; new patients 0.606 (11% of rows). Task 5 key: T1 time-ordered, T2 grouped, T3 random, T4 grouped, T5 time-ordered; four of five must match (`data/reference/validation_tasks_key.json`). |
| 2.4 | ROC AUC 0.998 as received; 0.902 without `billed_sar`; 0.680 without `patient_no_show_rate` (88.5% of the gain; equals the row's own outcome for patients seen once); 0.637 with grouped folds and `patient_code` dropped (overlap was 89%). Honest rebuild on time-ordered folds: 0.723. |

Accept any wording of a reason in Lab 2.3 that names how the rows at use differ from the rows in hand. In Lab 2.4 the order of the three removals may differ; the before and after of each must be reported.

## Day 3

| Lab | Expected |
|---|---|
| 3.1 | At 0.5: TP 243, FP 122, FN 1,512, TN 7,111; precision 0.666, recall 0.138, F1 0.229. At 0.30: 0.458, 0.373, 0.411. At 0.15: 0.311, 0.714, 0.433. Average precision 0.442 (boosted), 0.439 (logistic); ROC AUC 0.737. Top quarter: precision 38.8%, recall 49.6%, saving SAR 1,361. |
| 3.2 | Mean prediction 0.179 (boosted), 0.457 (class weights); observed 0.195. Brier on months 19 to 20: 0.2090 weighted, 0.1369 calibrated, 0.1366 unweighted, 0.1581 base rate. Best threshold 0.25 (break-even 0.267): 20% called, saving SAR 1,486. The same threshold on the uncalibrated weighted model: 84% called, SAR -1,578. |
| 3.3 | At 0.267: recall 42.5%, false alarms 13.6%. Worst slice: TAF-2, 522 rows, ROC AUC 0.515, interval 0.449 to 0.576, recall 15.5%. Next: referral 0.680 (0.631 to 0.727), age 0 to 17 0.708 (0.675 to 0.739). |
| 3.4 | Change A (distance from the district): TAF-2 0.562, overall 0.739; dropped. Change B (slot hour): TAF-2 0.718, overall 0.744, largest fall in another slice 0.004; kept. Saving, top quarter: SAR 1,361 to 1,536. |

In Lab 3.4 a participant may argue for keeping change A as well. The expected verdict is to drop it: its effect at TAF-2 lies inside the slice's interval.

## Day 4

| Lab | Expected |
|---|---|
| 4.1 | Fold differences in average precision: +0.012, +0.005, +0.024, +0.009, +0.013. Observed difference +0.0124, paired bootstrap interval +0.0059 to +0.0198. Saving: SAR +116 (+46 to +201). Against the minimum of SAR 150: undecided. |
| 4.2 | Untuned on the three outer folds: 0.4087, 0.4384, 0.4669. Winner's curse: +0.0127 on the months used to choose, -0.0039 on fresh months. Nested: tuned 0.4380, untuned 0.4380; difference +0.0000 (-0.0035 to +0.0037). The chosen setting differs between outer folds. |
| 4.3 | 31,812 attended appointments; median wait 19 minutes, mean 21.7. MAE: overall median 10.60, clinic median 10.04, ridge 9.51, boosted 8.94, boosted with the absolute-error objective 8.82 (its RMSE is higher: 12.37 against 12.08). Largest error by clinic: JED-3, 13.4 minutes. Monthly forecast stretch, error as a share of the mean over months 37 to 48 (last value, seasonal naive, seasonal naive × growth): childhood schedule 43.1%, 7.9%, 6.0%; hepatitis B 7.2%, 11.1%, 11.4%; influenza 63.5%, 9.9%, 6.9%; travel 61.8%, 42.7%, 57.1%. Travel doses fell by about 40% from month 40, when a public programme took over part of them. |
| 4.4 | Installed versions equal the lock file. Two runs and a clean clone agree to 0.000000. Test months: rule 0.264, logistic 0.477, boosted 0.500 average precision; ROC AUC 0.597, 0.745, 0.762; saving SAR 97, 1,975, 2,134; base rate 0.213. The harms are free text: each must name a person, not only a cost. |

Lab 4.4 clones the last commit of the working folder (or the public repository in Colab). A participant with uncommitted changes sees the clone disagree: that is the lesson, not a fault.

## Capstone datasets

Each supplied dataset in `capstone/` has the same structure: repeated entities, a time column, a change part of the way through, one column that is hardly recorded at one site, and two planted leaks.

| Dataset | Target | Entity | Time | Column recorded after the outcome | Aggregate that reads the future | Missing at the first site |
|---|---|---|---|---|---|---|
| `wadi_renewals.csv` | `lapsed` | `member_id` | `period_end` | `exit_survey_score` | `member_lapse_rate` | `age` at WADI-A |
| `jisr_retests.csv` | `failed` | `vehicle_id` | `inspection_date` | `retest_fee_sar` | `vehicle_fail_rate` | `mileage_thousand_km` at JISR-1 |
| `itqan_completions.csv` | `dropped` | `learner_id` | `start_date` | `certificate_issued` | `learner_drop_rate` | `placement_score` at ITQAN-RYD |

In each, the first value of the first category column (the `monthly` plan, for Wadi) lowers the risk in the first 60% of the period and raises it afterwards: a random split hides this and time-ordered folds show it. The expected validation scheme is time-ordered, with a grouped check when the question concerns new entities. A full audit names both leaks with the score before and after each removal, and rebuilds the aggregate from earlier rows only.

## Pre-work

The ten self-check answers are in `data/reference/prework_key.json` and are computed on the full table, whatever the mode.
