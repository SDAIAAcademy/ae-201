<!-- academy:title -->
# Machine Learning Foundations and Model Evaluation

أسس تعلم الآلة وتقييم النماذج

AI Engineering Track · SDAIA Academy · AE-201 · Level 200

Build a tabular prediction model and evaluate it the way it will be used: the task and its framing, a baseline, a pipeline, honest validation, labels you can trust, a threshold from costs, and a comparison with an interval

Participants build and evaluate a tabular prediction model the way it will be used. The course serves both the AI Engineering and the Data Science badges. On synthetic appointment data from a fictional clinic network they frame the prediction and choose the kind of task, prepare features inside one pipeline used for training and serving, set a baseline, move to regularised linear models and boosted trees tuned without fooling themselves, choose a validation scheme that matches time and patient grouping, find and remove planted leakage, pick metrics and a threshold from the cost of each error, analyse errors by slice, test whether the labels can be trusted, and compare models, including automated and pretrained challengers, with an interval rather than a single score, before and after a model is in use. Every result is reproduced from a script with a fixed seed and each version gets a model card.

**Format:** Intensive: 4 teaching days of four sessions and a capstone day, with guided pre-work and a tracked follow-up task

**Course page:** https://sdaiaacademy.github.io/ae-201/
<!-- /academy:title -->

## Outcomes

| | Outcomes | Level | Evidence |
|---|---|---|---|
| LO1 | Distinguish random, grouped and time-ordered validation and state which one each described prediction task requires, given five short task descriptions with their data-collection process | Awareness | a table with the chosen scheme and a one-line reason per task, matching the reference on at least four of five |
| LO2 | Prepare a feature pipeline that imputes, encodes and scales inside cross-validation so that no statistic is computed on held-out rows, given the clinic appointment table with missing values, dates and high-cardinality categories | Applied | a pipeline script that runs end to end with a fixed seed and passes a provided leakage test |
| LO3 | Implement a baseline, a regularised linear model and a gradient-boosted tree model and score each on the same validation splits, given the prepared features and a time-ordered split | Applied | a results table with the mean and spread over folds for the three models |
| LO4 | Analyse a dataset for target leakage and train-test contamination and remove each problem found, given the appointment data with three planted leaks: a column recorded after the visit, repeated patients across splits and a future aggregate | Applied | a leakage audit note naming each leak, how it was found and the score before and after removal |
| LO5 | Compute ranking, threshold and calibration metrics and choose an operating threshold from a stated cost of each error type, given validation probabilities and the clinic's cost table for missed no-shows and needless reminder calls | Applied | a precision-recall curve, a calibration plot and the chosen threshold with its expected cost |
| LO6 | Analyse errors by subgroup and slice to find where the model fails, then test one data or feature change aimed at the worst slice, given validation predictions joined to clinic, age band and booking channel | Applied | an error table for at least three slices and the measured effect of the change on every slice |
| LO7 | Evaluate whether a challenger model beats the baseline using a paired comparison with a confidence interval and a stated minimum effect, given two trained models, the validation folds and a minimum improvement set by the clinic | Performance | a one-page comparison memo whose numbers a reviewer reproduces from the repository |

<!-- academy:units -->
## Units

| Unit | Title | Sessions | Slides |
|---|---|---|---|
| Day 1 | Frame and prepare | A prediction is a decision: framing and task choice; Baselines before models; Features in a pipeline; Time, history and one implementation | [`slides/day1.html`](slides/day1.html) |
| Day 2 | Models and validation | Linear models and regularisation; Boosted trees and an honest search; The validation scheme decides the score; Hunting leakage | [`slides/day2.html`](slides/day2.html) |
| Day 3 | Metrics, errors and labels | Metrics that match the decision; Calibration by bands and thresholds; Errors by slice, and one fix; Labels you can trust | [`slides/day3.html`](slides/day3.html) |
| Day 4 | Compare, adopt and report | Is the challenger better; Automated and pretrained challengers on equal terms; Champion and challenger in use; Reproducible results, a review and a model card | [`slides/day4.html`](slides/day4.html) |
| Capstone | Capstone: a prediction project and its defence |  | [`slides/capstone.html`](slides/capstone.html) |
<!-- /academy:units -->

## Case study

**Rayhan Family Clinics** is a fictional private network of 12 family clinics in four cities. Every lab works on its 60,000 synthetic appointments over two years (12,164 patients), to build and evaluate **Hadir**, a model that ranks tomorrow's appointments by the risk of a no-show for the desk that makes reminder calls. Two supplied files extend it: an audit of 600 labels coded twice (Day 3) and a vendor's scores for four months (Day 4).

The data are synthetic and generated with a fixed seed by `labs/prepare_data.py`; no row describes a real person. They are modelled on health appointments, so the course treats them as sensitive. Planted on purpose: same-day bookings that cannot be scored the evening before, missing and impossible values, a patient habit that only history features explain, a change in the booking app in month 15, three leaks in a received notebook (a column recorded after the visit, an aggregate that reads the future, repeated patients across random splits) and one clinic where the first model fails.

The people of the case, by role: the medical director (decides whether the model is used), the patient access manager (owns the reminder-call desk and its cost table), the data protection officer, the operations analyst whose first notebook leaks, and the machine learning engineer (the participant's role).

<!-- academy:labs -->
## Labs

Every lab is a notebook in `labs/`. Open it in Google Colab from the course page, or run it locally with `uv`. Exercises raise `NotImplementedError` until they are done; the reference versions are in `labs/solutions/`.

| | Session | Lab | File |
|---|---|---|---|
| 1.1 | Day 1 · Session 1 | Frame the no-show task | [`D1_1_frame.ipynb`](labs/D1_1_frame.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_1_frame.ipynb) |
| 1.2 | Day 1 · Session 2 | Two baselines on a holdout | [`D1_2_baselines.ipynb`](labs/D1_2_baselines.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_2_baselines.ipynb) |
| 1.3 | Day 1 · Session 3 | One pipeline inside cross-validation | [`D1_3_pipeline.ipynb`](labs/D1_3_pipeline.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_3_pipeline.ipynb) |
| 1.4 | Day 1 · Session 4 | Three history features and a parity test | [`D1_4_history.ipynb`](labs/D1_4_history.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_4_history.ipynb) |
| 2.1 | Day 2 · Session 1 | Five regularisation strengths | [`D2_1_regularisation.ipynb`](labs/D2_1_regularisation.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_1_regularisation.ipynb) |
| 2.2 | Day 2 · Session 2 | Boosted trees and a nested search | [`D2_2_boosting_search.ipynb`](labs/D2_2_boosting_search.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_2_boosting_search.ipynb) |
| 2.3 | Day 2 · Session 3 | One model, three schemes | [`D2_3_validation_schemes.ipynb`](labs/D2_3_validation_schemes.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_3_validation_schemes.ipynb) |
| 2.4 | Day 2 · Session 4 | Three planted leaks | [`D2_4_leakage.ipynb`](labs/D2_4_leakage.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_4_leakage.ipynb) |
| 3.1 | Day 3 · Session 1 | Three thresholds and a curve | [`D3_1_metrics.ipynb`](labs/D3_1_metrics.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_1_metrics.ipynb) |
| 3.2 | Day 3 · Session 2 | Calibrate and choose a threshold | [`D3_2_calibration_threshold.ipynb`](labs/D3_2_calibration_threshold.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_2_calibration_threshold.ipynb) |
| 3.3 | Day 3 · Session 3 | Errors by slice, and one fix | [`D3_3_slices.ipynb`](labs/D3_3_slices.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_3_slices.ipynb) |
| 3.4 | Day 3 · Session 4 | Labels you can trust | [`D3_4_label_quality.ipynb`](labs/D3_4_label_quality.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_4_label_quality.ipynb) |
| 4.1 | Day 4 · Session 1 | A paired bootstrap | [`D4_1_paired_bootstrap.ipynb`](labs/D4_1_paired_bootstrap.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_1_paired_bootstrap.ipynb) |
| 4.2 | Day 4 · Session 2 | Challengers from a tool and a vendor | [`D4_2_challenger.ipynb`](labs/D4_2_challenger.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_2_challenger.ipynb) |
| 4.3 | Day 4 · Session 3 | Champion and challenger in use | [`D4_3_mirrored.ipynb`](labs/D4_3_mirrored.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_3_mirrored.ipynb) |
| 4.4 | Day 4 · Session 4 | Reproduce, review, model card | [`D4_4_reproduce_model_card.ipynb`](labs/D4_4_reproduce_model_card.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_4_reproduce_model_card.ipynb) |
<!-- /academy:labs -->

## Capstone

A tabular prediction project on one of three supplied synthetic datasets or an approved public one, submitted as a public repository whose README reports the baseline, the chosen model, the validation scheme, a leakage audit, subgroup errors and a paired comparison with an interval, followed by an eight-minute defence and four minutes of questions

**Submission:** A link to a public GitHub repository: the scripts, the lock file and the fixed seed, and a README that reports the baseline, the chosen model, the validation scheme, the leakage audit, errors by subgroup, the paired comparison with its interval and the limits of the validation.

The three supplied datasets, the brief, the rubric and the README template are in `labs/capstone/`. Each participant works alone and defends the project live: in the questions the assessor changes one split or one threshold, and the participant predicts the effect before re-running it.

| Criterion | Weight |
|---|---|
| Framing and baseline | 15 |
| Pipeline and validation | 25 |
| Leakage audit | 20 |
| Metrics, threshold and error analysis | 25 |
| Comparison and reproducibility | 15 |

## How the course is organised

- **Pre-work** (about two hours): `labs/00_prework_dataframes.ipynb`, a refresher on dataframes and plotting with ten self-check questions, followed by a supervised entry quiz on the first morning.
- **Four teaching days**, four sessions each: about 25 minutes of concepts, one checkpoint, one 25-minute lab. Every lab starts from a supplied table or supplied predictions, so no lab depends on an earlier one, and every lab has a solution.
- **Capstone day**: the defence of the project.
- **Follow-up task** (within two weeks, tracked): the comparison memo repeated on a public tabular dataset, in `labs/followup/`.

**Assessment.** A supervised entry quiz and exit check of fundamentals without AI assistance (20%), the capstone repository scored on the rubric above (60%) and the live defence (20%). Passing: 70% overall, with at least 60% on the rubric and at least 60% on the supervised check. The questions of the supervised check are not in this repository.

**AI policy.** AI-off for the entry quiz, the exit check and the first attempt at each day's core step (the pipeline in Lab 1.3, the split in Lab 2.3, the metric in Lab 3.1). AI-tutor for the other labs and the extensions: an assistant hints and explains and does not write the code. AI-full in the capstone, which the participant defends live.

**Responsible use.** Features are checked for proxies of protected attributes, errors are reported by age band and clinic, and the model card states who is harmed by each kind of wrong prediction. Lab 1.1 asks which columns a real clinic could justify under the data minimisation principle of the Personal Data Protection Law, and the capstone README must state the limits of its validation.

## Prerequisites

- FN-101 Python for Data and AI Work
- FN-103 Mathematics for Machine Learning: Vectors, Gradients and Probability
- FN-104 SQL and Data Wrangling
- FN-105 How Machine Learning and Language Models Work
- Writes Python functions and uses dataframes to filter, join and group a table
- Computes a mean, a variance and a conditional probability by hand

<!-- academy:tools -->
## Tools

Each line is a capability; the examples are interchangeable.

- **Python environment and project manager:** uv, pip with venv
- **Notebook:** JupyterLab, marimo, a free hosted notebook service
- **Dataframes:** pandas, Polars
- **Classical machine learning library:** scikit-learn, statsmodels
- **Gradient-boosted trees:** LightGBM, XGBoost, CatBoost
- **Statistics and resampling:** SciPy, NumPy
- **Plotting:** Matplotlib, seaborn, Altair
- **Version control and repository host:** Git with GitHub, Git with GitLab
<!-- /academy:tools -->

<!-- academy:sources -->
## Sources

### National references

- [Personal Data Protection Law (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf)
- [Implementing Regulation of the Personal Data Protection Law (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLaw.pdf)
- [Data Classification Policy (National Data Management Office, SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/DataClassificationPolicy.pdf)
- [Principles of AI Ethics (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf)
- [AI Bias Reference Guide, first edition (SDAIA, May 2026)](https://sdaia.gov.sa/en/MediaCenter/KnowledgeCenter/ResearchLibrary/EN-AI-BIAS.pdf)

### Pipelines, validation and leakage

- [scikit-learn user guide: Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn user guide: Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html)
- [scikit-learn user guide: Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html)
- [scikit-learn user guide: Imputation of missing values](https://scikit-learn.org/stable/modules/impute.html)
- [scikit-learn user guide: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Kapoor and Narayanan (2022). Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048)
- [Zinkevich. Rules of Machine Learning: Best Practices for ML Engineering (training-serving skew)](https://developers.google.com/machine-learning/guides/rules-of-ml)

### Models and search

- [scikit-learn user guide: Linear models](https://scikit-learn.org/stable/modules/linear_model.html)
- [scikit-learn user guide: Ensembles (forests and gradient boosting)](https://scikit-learn.org/stable/modules/ensemble.html)
- [LightGBM documentation: Parameters tuning](https://lightgbm.readthedocs.io/en/latest/Parameters-Tuning.html)
- [scikit-learn user guide: Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html)
- [scikit-learn user guide: Tuning the hyper-parameters of an estimator](https://scikit-learn.org/stable/modules/grid_search.html)
- [Cawley and Talbot (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://jmlr.org/papers/v11/cawley10a.html)
- [AutoGluon documentation: Tabular essentials](https://auto.gluon.ai/stable/tutorials/tabular/tabular-essentials.html)
- [Hollmann and others (2025). Accurate predictions on small data with a tabular foundation model. Nature](https://doi.org/10.1038/s41586-024-08328-6)

### Metrics, calibration and comparison

- [scikit-learn user guide: Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [scikit-learn user guide: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [SciPy reference: scipy.stats.bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)
- [Kohavi, Tang and Xu (2020). Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing](https://doi.org/10.1017/9781108653985)

### Label quality

- [Cohen (1960). A Coefficient of Agreement for Nominal Scales. Educational and Psychological Measurement](https://doi.org/10.1177/001316446002000104)
- [Northcutt, Athalye and Mueller (2021). Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks](https://arxiv.org/abs/2103.14749)

### Reproducibility and reporting

- [uv documentation: Locking and syncing](https://docs.astral.sh/uv/concepts/projects/sync/)
- [Mitchell and others (2018). Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993)
- [pandas user guide: Group by: split-apply-combine](https://pandas.pydata.org/docs/user_guide/groupby.html)
- [pandas user guide: 10 minutes to pandas](https://pandas.pydata.org/docs/user_guide/10min.html)
<!-- /academy:sources -->

### National references

- Personal Data Protection Law: https://sdaia.gov.sa/en/SDAIA/about/Documents/PersonalDataProtectionLaw.pdf
- Implementing Regulation of the Personal Data Protection Law: https://sdaia.gov.sa/en/SDAIA/about/Documents/ImplementingRegulationPersonalDataProtectionLaw.pdf
- Data Classification Policy (National Data Management Office): https://sdaia.gov.sa/en/SDAIA/about/Documents/DataClassificationPolicy.pdf
- Principles of AI Ethics (SDAIA): https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf
- AI Bias Reference Guide, first edition (SDAIA, May 2026): https://sdaia.gov.sa/en/MediaCenter/KnowledgeCenter/ResearchLibrary/EN-AI-BIAS.pdf
