# Changes

## 2027.5.0 (2026-12-16)

Pacing and terms: the course now stands on its own, introduces each standard term where it teaches or first needs it, and reveals results in speaking order. No data, lab, capstone brief, checkpoint key or practice-question key changed.

- Added: `course-map` (day 1, after the agenda), the whole course map (engine 1.1.0), and the `terms` list in `course.json`: `academy check` now warns if a slide uses one of the 61 terms where no `<dfn>` defines it.
- Added: `course-assumes` (day 1, session 1), a five-line recap of what the course assumes (feature and label; cross-validation, folds, validation set and test set; a linear model and a decision tree; precision and recall; leakage), one line per press, with FN-105 named for depth.
- Recaps: the three slides that recalled FN-105 (`what-leakage-is`, `four-counts`, `average-hides`) no longer name FN-105 on the slide; each opens with a one-line recap callout (leakage; the threshold and the confusion matrix; errors by group), and F1 and F1 by class stay this course's own on `four-counts`. One-line recap callouts also bring back overfitting and underfitting (`why-penalty`) and the random forest (`boosting`).
- Terms: 61 terms are introduced or recapped on the slide that teaches or first needs them (`<dfn>`), among them baseline, ROC AUC, average precision, imputation, one-hot and target encoding, pipeline, train-serve skew, logistic regression, regularisation, log loss, bias and variance, boosting, extrapolation, nested validation, grouped and time-ordered splits, repeated k-fold, target leakage, train-test contamination, F1, release gate, calibration, class weights, Brier score, slice, Cohen's kappa, noise ceiling, challenger, champion, bootstrap, minimum effect, mirrored run, hold-back, lock file and model card. Uses before the definition were reworded (for example "A pipeline makes the rule" became "One object makes the rule"; "a feature or a threshold" became "a feature or a setting" on day 2).
- Headings: result-first headings on predict-then-reveal slides became questions, with the result in the last fragment (`beyond-the-range`, `same-folds-table`, `change-b`, `kappa`, `two-intervals`), and statement headings that gave away a press became neutral, with the claim in the last fragment (`capacity-and-saving`, `history-gain`, `capacity-point`, `calibration-table`, `class-weights`, `threshold-needs-calibration`, `noise-ceiling`, `equal-terms`); `mae-mape` no longer names MAE and MAPE in its heading; two checkpoint headings no longer read as "What is ..." questions. The ladders that open days 2 to 4 show the day titles only; day 1's ladder gave way to the course map.
- Fragments: slides with three or more points, a flow, a comparison or a result to predict reveal in speaking order, arrows with their step; every edited slide's notes say what each press shows and the question to ask before it. On `task-choice` and `review-notebook` the question stays on screen and only its answer is a step. The capstone deck reveals its lists the same way.
- Sessions: the summaries of day 2, session 4 and day 3, session 1 now lead with what each session adds.

## 2027.4.1 (2026-12-15)

- Day 3, session 3: `average-hides` is marked as a recall of FN-105 (errors by group, reported with their counts); its notes say so in one sentence and name what this session adds (ranking quality by slice, intervals for small slices, a fix checked on every slice).

## 2027.4.0 (2026-12-15)

- Day 1, session 3: new slide `ordered-categories`, integer codes for an ordered category (the rule card's lead-time band) in its order and sorted as text, and how a logistic regression and a tree read them. Its figures come from the new `ordinal` segment of `labs/_tools/slide_figures.py`. The session outcome and summary name nominal and ordered categories. To keep Day 1 within 2,600 words on screen, detail moved to the notes on `checks-first`, `missing-not-random`, `missing-flag-decision`, `leak-test` and `known-at-the-moment`, and `case-clinic-network`, `majority-trap`, `rule-card`, `ranking-scores`, `high-cardinality`, `calendar-features` and `next` are worded more briefly.
- Day 2, session 4: `what-leakage-is` is now a recall of FN-105 (what leakage is, and its kinds) beside the received notebook; `leak-kinds` keeps the map of each kind to the notebook, and the definitions move to its notes. The session summary and first outcome name the audit of a received notebook.
- Day 3, session 1: `four-counts` and `precision-recall` are merged into one recall slide, `four-counts`, that cites FN-105 for the confusion matrix, precision and recall; F1 and F1 by class stay. The thresholds, the two curves under imbalance, the release gate and the desk's capacity are unchanged. The session summary says so.
- Bank: `q-lo2-ordered-bands`, an exam-style practice question on ordered codes for a linear model and a tree.

## 2027.3.0 (2026-12-14)

One shared course on the AI Engineering and Data Science paths: AE-201 absorbs DS-204. Sixteen teaching sessions kept; overlapping sessions merged to make room.

- Badge: AI Engineering and Data Science (Assistant level). Audience adds analysts. Outcomes LO1 to LO7 extended (task type, invalid values and unseen categories, one implementation, repeated test-set use, calibration by bands and recall floors, label agreement, automated and vendor challengers before and after use, a model card per version).
- Day 1: session 1 adds task choice (classification, regression, ranking) and MAE and MAPE by hand (Lab 1.1, task 6); session 4 becomes "Time, history and one implementation" with train-serve skew and a parity test (Lab 1.4, task 6).
- Day 2: session 2 becomes "Boosted trees and an honest search": the forest and importance slides go; extrapolation beyond the training range, the winner's curse, test-set reuse and the nested search move here from Day 4 (Lab 2.2 replaces Labs 2.2 and 4.2). Session 3 adds small holdouts and repeated folds.
- Day 3: session 1 adds a release gate (recall floor, per-class gates); session 2 becomes calibration by bands (the logit and softmax slides go to AE-202); sessions 3 and 4 merge into "Errors by slice, and one fix" with a representativeness slide (Lab 3.3 replaces Labs 3.3 and 3.4); new session 4 "Labels you can trust": kappa by hand, a written rule, the noise ceiling, a relabelling plan (Lab 3.4, data/label_audit.csv).
- Day 4: session 2 "Automated and pretrained challengers" (Lab 4.2, a readable stand-in tool and data/vendor_scores.csv) replaces the nested search; session 3 "Champion and challenger in use" (Lab 4.3: volunteer pilot, mirrored run, disagreements, hold-back) replaces regression and forecasting (forecasting is DS-304's); session 4 adds the review of a received notebook and a model card per version.
- Removed: labs D2_2_trees_boosting, D3_4_fix_one_failure, D4_2_nested_search, D4_3_waiting_time; data/slice_errors.csv, data/monthly_counts.csv, _tools/make_monthly.py.
- Added: labs D2_2_boosting_search, D3_4_label_quality, D4_2_challenger, D4_3_mirrored; _tools/make_audit_vendor.py; slide figures for extrapolation and small holdouts in _tools/slide_figures.py.
- Bank: 23 exam-style practice items (two "Choose TWO"), three items removed with their topics (importance, seasonal naive, logit threshold), references of moved items updated.
- Pace: every day within 1,900 to 2,600 words on screen.
- Sources: Cohen (1960), Northcutt and others (2021), Zinkevich's Rules of Machine Learning, Kohavi, Tang and Xu (2020), AutoGluon, Hollmann and others (2025).
- Review (2026-12-15): LightGBM runs on one thread in `boosted()` (two threads could stall a participant notebook; scores unchanged); Day 1 names one-hot encoding and shows why integer codes do not suit a nominal column, and the task-choice table says clustering; the noise ceiling (Day 3, Lab 3.4) binds a model of the true events, not every model; Day 4 asks the licence and data-destination questions before a challenger contest (recall of FN-106 and AE-207); the capstone names the next Data Science path courses; Lab 4.4's review asks for the course's time-ordered split; three case-length practice items (`q-lo2-region-codes`, `q-lo5-meter-visits`, `q-lo1-new-pharmacies`) and a clearer `q-lo6-next-year-mix`.
- Case study: the case organisation, its model and the three capstone organisations are described instead of named (a private network of family clinics and the no-show model; a gym chain, a vehicle inspection operator and a training institute). Clinic codes use neutral city codes (`C1-1` to `C4-2`, cities `C1` to `C4`) instead of city prefixes; the data were regenerated with the same seeds and hold the same numbers. The helpers module is renamed `labs/clinics.py` (`import clinics as U`); the capstone files are `gym_renewals.csv`, `inspection_retests.csv` and `training_completions.csv`, with sites `CLUB-A` to `CLUB-I`, `CENTRE-1` to `CENTRE-7` and `BRANCH-1` to `BRANCH-ONLINE`; model versions are `noshow-1` to `noshow-3`; the case slide of Day 1 has the id `case-clinic-network`.

## 2027.2.0 (2026-11-24)

- Added: `missing-flag-decision` (day 1): when a missing value carries the outcome, and a missingness flag beside imputation.
- Added: `serving-shape` (day 1): categories unseen in training, and an encoder that keeps the width of the feature matrix at serving time.
- Added: `logit-threshold` and `sigmoid-softmax` (day 3): converting logits to probabilities with the sigmoid or softmax before a threshold, and spotting a threshold applied to raw scores.
- Added: `forecast-frame`, `seasonal-naive` and `forecast-by-category` (day 4): a monthly forecast per category with a trend and a season, a seasonal-naive baseline, a time-ordered split and the error per category.
- Added: a stretch item in Lab 4.3, a monthly forecast per vaccine group, with its solution, check and reference result; the data in `labs/data/monthly_counts.csv`.
- Added: four practice questions: `q-lo2-missing-informative`, `q-lo2-serving-width`, `q-lo5-logit-threshold`, `q-lo3-seasonal-naive`.
- Added: `labs/_tools/make_monthly.py` and `labs/_tools/slide_figures.py`, which compute every new figure.
- README: the case study names the monthly series.
- Tightened: `checks-first` (day 1), `operating-note` (day 3); the content of `mae-rmse` (day 4) moved into `regression-baseline`, and the slide was removed.
