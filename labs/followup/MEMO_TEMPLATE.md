# Comparison memo: [challenger] against [baseline] for [decision]

**Dataset.** [name, source address, licence, rows, date retrieved]

**Question.** Does [challenger] beat [baseline] by at least [minimum effect, with its unit], the smallest
difference that would change what we do? [Why that minimum.]

**Method.** [Target, unit, moment. Validation scheme and why. Both models in the same pipeline, scored on the
same rows. Number of bootstrap resamples, what was resampled, the seed.]

| | Baseline | Challenger | Difference | 95% interval |
|---|---|---|---|---|
| [ranking score] | | | | |
| [decision score, in the decision's own unit] | | | | |

**Verdict.** [Adopt / keep the baseline / undecided], because [the interval against zero and against the
minimum effect].

**Limits.** [What the comparison does not show: dependence between rows, one dataset, one period, how many
comparisons were run.]

**Reproduce.** [The commands, from a clean clone.]
