# Changes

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
