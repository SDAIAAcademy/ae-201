# [Project title]

[One sentence: the decision this model serves, for whom.]

## 1. Framing

- **Decision:** [who decides what, when, with what capacity]
- **Target, unit, moment:** [column; one row is ...; the prediction is made ...]
- **Population:** [which rows can be scored at that moment; how many were left out and why]
- **Costs:** [the cost of each kind of error, and where the figures come from]
- **Columns left out, and why:** [recorded after the outcome; not needed for the purpose]

## 2. Baseline

| Baseline | Ranking score | Decision score |
|---|---|---|
| [majority or "act on nobody"] | | |
| [a rule someone could write on a card] | | |

## 3. Pipeline and validation

- **Preparation:** [imputation, encoding, scaling; all inside one pipeline]
- **Leakage test:** [which test, and its result]
- **Validation scheme:** [random, grouped or time-ordered; the reason, from how the model will be used]
- **Test block:** [which rows; opened once, on which date]

## 4. Leakage audit

| Leak | How it was found | Score before | Score after |
|---|---|---|---|
| | | | |

## 5. Models

| Model | Mean over folds | Spread over folds |
|---|---|---|
| Baseline | | |
| Regularised linear model | | |
| Gradient-boosted trees | | |

## 6. Metrics and threshold

[The precision-recall curve and the calibration plot, as images. The chosen threshold, how it follows from the
costs, the share of cases acted on and the expected cost or saving.]

## 7. Errors by slice

| Slice | n | Rate | Recall | False alarms | Ranking inside the slice |
|---|---|---|---|---|---|
| | | | | | |

**Worst slice:** [name; interval]. **Change tested:** [one feature or data change]. **Effect on every slice:**
[table or sentence; the largest fall in any slice].

## 8. Comparison

[Challenger against baseline on the same rows: the difference, its 95% interval, the minimum effect stated in
advance, and the verdict: adopt, keep the baseline, or undecided.]

## 9. Who is harmed, and limits

- **A missed case harms:** [...]
- **A false alarm harms:** [...]
- **This validation does not show:** [...]

## 10. Reproduce

```
[the commands, from a clean clone, with the seed]
```

[Environment: the lock file; the versions that matter.]
