# Capstone: a prediction project and its defence

You build and evaluate one tabular prediction model, alone, and defend it live: eight minutes to present, four
minutes of questions. In the questions the assessor changes one split or one threshold; you predict the effect,
then re-run it in front of the room.

## Choose a dataset

Three synthetic datasets are supplied (Lab 4.4 lists them from `datasets.json`). The organisations are
fictional and no row describes a real person.

| File | Organisation | Question |
|---|---|---|
| `gym_renewals.csv` | A chain of nine gyms | Which memberships that end next month will not be renewed? |
| `inspection_retests.csv` | An operator of seven vehicle inspection centres | Which vehicles booked for inspection next week will fail? |
| `training_completions.csv` | An institute that runs short professional courses | Which enrolments starting next month will be dropped? |

Each table has repeated entities, a time column, a change part of the way through, missing values and planted
leakage. Nobody tells you which columns leak: the audit is part of the work. The decision and its costs are in
`datasets.json`.

A public tabular dataset is the fourth option. Get it approved by the trainer on Day 4: it needs a decision you
can state, at least 5,000 rows, a time or a group structure, and a licence that allows the use.

## What you submit

A link to a **public repository** with:

- the scripts or notebooks, a lock file and a fixed seed, so that a reviewer re-runs every number from a clean
  clone;
- a `README.md` written from `TEMPLATE_README.md`, with every section filled.

`starter.py` loads a dataset and prints what the first hour needs. Use it or start from nothing.

## How it is scored

| Criterion | Weight | Full marks look like |
|---|---|---|
| Framing and baseline | 15 | Target, unit, moment and population stated from the decision; a rule baseline scored on the validation rows |
| Pipeline and validation | 25 | One pipeline fitted on training rows only; a validation scheme chosen for the task, with the reason; a test block opened once |
| Leakage audit | 20 | Each leak named, how it was found, the score before and after its removal |
| Metrics, threshold and error analysis | 25 | A precision-recall curve, a calibration plot, a threshold from the stated costs; errors for at least three slices; one tested change with its effect on every slice |
| Comparison and reproducibility | 15 | A paired comparison with a 95% interval against a stated minimum effect; the numbers reproduce from the repository |

The capstone repository is 60% of the grade, the live defence 20%, and the supervised check of fundamentals 20%.
To pass: 70% overall, with at least 60% on this rubric and at least 60% on the supervised check.

## AI policy

AI-full: use any assistant. You defend every number yourself, your commit history and run logs are part of the
evidence, and the re-run in the defence is yours alone.

## Responsible use

State who is harmed by each kind of wrong prediction. Report errors by subgroup. Leave out columns the decision
does not need, and say which. State the limits of your validation: what it does not show.
