---
course: "Machine Learning Foundations and Model Evaluation"
code: "AE-201"
version: "2027.4.1"
deck: "capstone"
day: 5
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-201/slides/capstone.html"
---

# Machine Learning Foundations and Model Evaluation

## Capstone: Capstone: a prediction project and its defence

Each participant defends a tabular prediction repository: eight minutes to present, four to answer, including one re-run the assessor chooses

#### [capstone#title] Capstone: a prediction project and its defence

*SDAIA Academy · Machine Learning Foundations and Model Evaluation*

Capstone: Each participant defends a tabular prediction repository: eight minutes to present, four to answer, including one re-run the assessor chooses

AI Engineering Track · 4 teaching days + capstone day · 8 min talk and demo · 4 min Q&A · AE-201

#### [capstone#agenda] How the day runs

*Capstone*

- **The supervised exit check**: fundamentals by hand, without AI assistance
- **Expectations and final preparation**: the rubric, a last clean-clone run
- **Defences**: eight minutes each, then four minutes of questions with one live re-run
- **Review and closing**: peer feedback, the trainer's review, the follow-up task

#### [capstone#the-task] One prediction project, built and evaluated as you would ship it

*What you defend*

- One of three supplied synthetic datasets, or an approved public one
- A public repository: scripts, lock file, fixed seed
- A README that reports seven things (next slide)
- Individual work; any assistant allowed; you defend every number

| Dataset | Question |
| --- | --- |
| A gym chain | Which memberships will not be renewed? |
| A vehicle inspection operator | Which booked vehicles will fail? |
| A training institute | Which enrolments will be dropped? |

#### [capstone#readme-reports] Seven things a reviewer looks for, in this order

*The README reports*

1. **The baseline:** a rule, scored on the validation rows
2. **The chosen model,** with the baseline and one other model on the same folds
3. **The validation scheme,** and why the task needs it
4. **A leakage audit:** each leak, how found, score before and after
5. **Errors by subgroup:** at least three slices, one tested change
6. **A paired comparison** with a 95% interval and a minimum effect
7. **The limits** of the validation, and who is harmed by each error

#### [capstone#rubric] The rubric

*How the repository is scored*

| Item | Value |
| --- | --- |
| Framing and baseline | 15% |
| Pipeline and validation | 25% |
| Leakage audit | 20% |
| Metrics, threshold and error analysis | 25% |
| Comparison and reproducibility | 15% |

> **Measured beats claimed.** A number a reviewer can re-run from a clean clone scores; a sentence that says the model "performs well" does not.

#### [capstone#format] 8 minutes to present, 4 to answer

*Format*

- **1 · The decision.** Who decides what, when, at what cost of each error. Target, unit, moment. One slide.
- **2 · What you built.** Baseline, pipeline, validation scheme, the leaks you found. Show the results table.
- **3 · What you measured.** Threshold from costs, the worst slice and your fix, the comparison with its interval, the limits.

> **Peer feedback.** After each defence, everyone writes one strength, one question and one suggestion.

#### [capstone#live-rerun] Predict first, then re-run

*In the four minutes of questions*

1. **1 · The assessor changes one thing** A split (random in place of time-ordered) or a threshold
2. **2 · You predict the effect** Up or down, roughly how much, and why
3. **3 · You re-run it** From your repository, on this screen

Then you explain one result the assessor selects from your README.

#### [capstone#running-order] Who presents when

*Running order*

| # | Presenter | Project |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |
| 7 |  |  |
| 8 |  |  |

#### [capstone#final-prep] Final preparation · 20 minutes

*Before the first defence*

Clone your own repository into a new folder and run it once more. Open the README on this screen.

#### [capstone#now-presenting] Defence

*Now presenting*

##### Questions and re-run

#### [capstone#review] What the defences showed

*Trainer review*

- **Strongest patterns.** What several projects got right.
- **Common gaps.** What most projects would fix next.
- **One surprise.** Something nobody expected.

#### [capstone#follow-up] The follow-up: the comparison memo on a public dataset

*Within two weeks*

- Choose a public tabular dataset with a decision you can state
- One baseline, one challenger, the same folds
- A paired bootstrap, a 95% interval, a minimum effect stated in advance
- One page, from `labs/followup/MEMO_TEMPLATE.md`

- **It is tracked.** Send the repository link to the trainer. The memo's numbers must come back from a clean clone. The task completes the course.

#### [capstone#what-next] Keep going

*After the course*

- **Your project stays yours:** keep it reproducible and add the next slice, the next month of data, the next comparison
- **AE-205 Deploying AI Services:** the saved pipeline of Lab 4.4 becomes a containerised, monitored service
- **AE-202 Deep Learning and Generative AI Fundamentals:** the same evaluation habits, on models that learn their own features
- **On the Data Science path, DS-305 and DS-304:** validating a model you did not build, and forecasting a series in time

#### [capstone#thanks] Thank you

*SDAIA Academy*

Machine Learning Foundations and Model Evaluation
