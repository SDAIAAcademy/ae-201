---
course: "Machine Learning Foundations and Model Evaluation"
code: "AE-201"
version: "2027.4.0"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-201/index.html"
---

# Machine Learning Foundations and Model Evaluation

أسس تعلم الآلة وتقييم النماذج

AI Engineering Track · 4 teaching days + capstone day · 26 hours · Level 200

Build a tabular prediction model and evaluate it the way it will be used: the task and its framing, a baseline, a pipeline, honest validation, labels you can trust, a threshold from costs, and a comparison with an interval

Participants build and evaluate a tabular prediction model the way it will be used. The course serves both the AI Engineering and the Data Science badges. On synthetic appointment data from a fictional clinic network they frame the prediction and choose the kind of task, prepare features inside one pipeline used for training and serving, set a baseline, move to regularised linear models and boosted trees tuned without fooling themselves, choose a validation scheme that matches time and patient grouping, find and remove planted leakage, pick metrics and a threshold from the cost of each error, analyse errors by slice, test whether the labels can be trusted, and compare models, including automated and pretrained challengers, with an interval rather than a single score, before and after a model is in use. Every result is reproduced from a script with a fixed seed and each version gets a model card.

**Who it is for:** Practitioners. Graduates and early-career developers or analysts who have completed the FN courses or passed the placement test, software engineers moving into AI work, and analysts moving into data science.

**Format:** Intensive: 4 teaching days of four sessions and a capstone day, with guided pre-work and a tracked follow-up task

## The case study

**A private network of family clinics.** A fictional private network of 12 family clinics in four Saudi cities (the case organisation). Participants work on 60,000 synthetic appointments over two years to build the no-show model, which ranks tomorrow's appointments by the risk of a no-show for the desk that makes reminder calls. All data are synthetic, generated with a fixed seed, with planted leakage, missing values, a change over time and one clinic where the first model fails.

## The course

### Day 1: Frame and prepare

Slides: https://sdaiaacademy.github.io/ae-201/slides/day1.md

- **Session 1: Frame the decision, then the task**
  - State the target, the unit and the moment of a prediction from the decision it serves
  - Separate the columns known at the moment of prediction from those recorded later, and justify the ones kept
  - Choose classification, regression or ranking from what the decision needs, and compute MAE and MAPE by hand
  - [Lab 1.1: Frame the no-show task (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_1_frame.ipynb)
- **Session 2: Baselines before models**
  - Build a majority-class baseline and say what its accuracy hides
  - Write a rule baseline from two columns and score it as a ranking
  - Price a call list with the desk's cost table
  - [Lab 1.2: Two baselines on a holdout (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_2_baselines.ipynb)
- **Session 3: Features in a pipeline**
  - Run data checks for invalid values and missing values, and test whether missingness carries information
  - Assemble imputation with indicator flags, encoding for nominal and ordered categories that accepts unseen ones, and scaling into one pipeline
  - Run the pipeline inside cross-validation and pass a leakage test
  - [Lab 1.3: One pipeline inside cross-validation (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_3_pipeline.ipynb)
- **Session 4: Time, history and one implementation**
  - Derive calendar features from two time stamps
  - Compute history features from earlier rows only and prove with a time-travel test that they do not read the future
  - Detect train-serve skew with a parity test between two implementations of a feature
  - [Lab 1.4: Three history features and a parity test (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_4_history.ipynb)

### Day 2: Models and validation

Slides: https://sdaiaacademy.github.io/ae-201/slides/day2.md

- **Session 1: Linear models and regularisation**
  - Explain what a logistic regression's coefficients say after scaling
  - Fit a model at several regularisation strengths and read the validation curve
  - Choose a strength from validation folds, not from the training score
  - [Lab 2.1: Five regularisation strengths (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_1_regularisation.ipynb)
- **Session 2: Boosted trees and an honest search**
  - Compare one deep tree with a boosted model on training and validation scores
  - Explain why a tree model cannot extrapolate beyond the range of its training data
  - Tune with nested validation and explain why the best score of a search, or of repeated looks at a test set, is optimistic
  - [Lab 2.2: Boosted trees and a nested search (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_2_boosting_search.ipynb)
- **Session 3: The validation scheme decides the score**
  - Distinguish random, grouped and time-ordered validation
  - Score one model under the three schemes and explain each gap
  - State which scheme a described task requires, and when a small holdout needs repeated folds
  - [Lab 2.3: One model, three schemes (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_3_validation_schemes.ipynb)
- **Session 4: Hunting leakage**
  - Name where each kind of leakage enters a received notebook
  - Find leaks with time stamps, an overlap check and feature importance
  - Report the score before and after removing each leak
  - [Lab 2.4: Three planted leaks (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_4_leakage.ipynb)

### Day 3: Metrics, errors and labels

Slides: https://sdaiaacademy.github.io/ae-201/slides/day3.md

- **Session 1: Metrics that match the decision**
  - Compute precision, recall and class F1 from a confusion matrix by hand
  - Read ROC and precision-recall curves and say when each misleads
  - Set a threshold from a recall floor, and a release gate on per-class metrics
  - [Lab 3.1: Three thresholds and a curve (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_1_metrics.ipynb)
- **Session 2: Calibration by bands and thresholds**
  - Read calibration band by band of predicted probability
  - Calibrate a model's probabilities on held-out rows
  - Choose an operating threshold from the cost of each error
  - [Lab 3.2: Calibrate and choose a threshold (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_2_calibration_threshold.ipynb)
- **Session 3: Errors by slice, and one fix**
  - Break errors down by slice with counts and an interval per slice, and check whom the data represents
  - Test one change aimed at the worst slice against the unchanged model
  - Report the effect of a change on every slice, not only the target
  - [Lab 3.3: Errors by slice, and one fix (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_3_slices.ipynb)
- **Session 4: Labels you can trust**
  - Compute agreement and Cohen's kappa between two labellers by hand
  - Estimate the noise ceiling that label errors put on any reported score
  - Write a labelling rule and a relabelling plan for the ambiguous cases
  - [Lab 3.4: Labels you can trust (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_4_label_quality.ipynb)

### Day 4: Compare, adopt and report

Slides: https://sdaiaacademy.github.io/ae-201/slides/day4.md

- **Session 1: Is the challenger better**
  - Compute paired differences between two models on the same validation rows
  - Put a bootstrap interval on a difference
  - Judge a difference against a stated minimum effect
  - [Lab 4.1: A paired bootstrap (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_1_paired_bootstrap.ipynb)
- **Session 2: Automated and pretrained challengers**
  - Run an automated challenger and score it on the champion's rows, features, metric and budget
  - Explain why a tool's own validation score can differ from the score on future months
  - Check a vendor's performance claim on the clinic's own months before adoption
  - [Lab 4.2: Challengers from a tool and a vendor (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_2_challenger.ipynb)
- **Session 3: Champion and challenger in use**
  - Explain why a pilot in self-selected units cannot separate the model from the unit
  - Compare two models in a mirrored run on the same rows, with a hold-back group when decisions change outcomes
  - Review the rows on which two models disagree
  - [Lab 4.3: Champion and challenger in use (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_3_mirrored.ipynb)
- **Session 4: Reproduce, review and a model card**
  - Re-run an experiment from a clean clone with a recorded seed and environment, and open the untouched test set once
  - Review someone else's notebook in a fixed order: rows, split, preparation, tuning, metric
  - Write a model card per version that states use, limits, changes and who is harmed by each error
  - [Lab 4.4: Reproduce, review, model card (25 min)](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_4_reproduce_model_card.ipynb)

### Capstone: Capstone: a prediction project and its defence

Slides: https://sdaiaacademy.github.io/ae-201/slides/capstone.md

## Capstone

A tabular prediction project on one of three supplied synthetic datasets or an approved public one, submitted as a public repository whose README reports the baseline, the chosen model, the validation scheme, a leakage audit, subgroup errors and a paired comparison with an interval, followed by an eight-minute defence and four minutes of questions

**What you submit:** A link to a public GitHub repository: the scripts, the lock file and the fixed seed, and a README that reports the baseline, the chosen model, the validation scheme, the leakage audit, errors by subgroup, the paired comparison with its interval and the limits of the validation

**Rubric:**

- Framing and baseline: 15%
- Pipeline and validation: 25%
- Leakage audit: 20%
- Metrics, threshold and error analysis: 25%
- Comparison and reproducibility: 15%

## Outcomes

- **LO1** Distinguish classification, regression and ranking tasks and random, grouped and time-ordered validation, and state which task type and scheme each described prediction task requires, given five short task descriptions with their data-collection process (Awareness) Evidence: a table with the task type, the chosen scheme and a one-line reason per task, matching the reference on at least four of five
- **LO2** Prepare a feature pipeline that checks invalid values, imputes with missing-value indicators, encodes categories including unseen ones and scales inside cross-validation, as one implementation for training and serving, given the clinic appointment table with missing values, dates and high-cardinality categories (Applied) Evidence: a pipeline script that runs end to end with a fixed seed and passes a provided leakage test and a parity test
- **LO3** Implement a baseline, a regularised linear model and a gradient-boosted tree model, tune with nested validation and score each on the same validation splits, given the prepared features and a time-ordered split (Applied) Evidence: a results table with the mean and spread over folds for the three models
- **LO4** Analyse a dataset for target leakage and train-test contamination, including repeated use of the test set, and remove each problem found, given the appointment data with three planted leaks: a column recorded after the visit, repeated patients across splits and a future aggregate (Applied) Evidence: a leakage audit note naming each leak, how it was found and the score before and after removal
- **LO5** Compute ranking, threshold and calibration metrics, read calibration by bands and choose an operating threshold from a stated cost of each error or a recall floor, given validation probabilities and the clinic's cost table for missed no-shows and needless reminder calls (Applied) Evidence: a precision-recall curve, a calibration plot and the chosen threshold with its expected cost
- **LO6** Analyse errors by subgroup and slice, and the agreement of the labels themselves, to find where the model fails, then test one data or feature change aimed at the worst slice, given validation predictions joined to clinic, age band and booking channel and a doubly labelled audit sample (Applied) Evidence: an error table for at least three slices, the labels' kappa and noise ceiling, and the measured effect of the change on every slice
- **LO7** Evaluate whether a challenger model, including one from an automated tool or a vendor, beats the incumbent using a paired comparison on the same rows with a confidence interval and a stated minimum effect, before and after the model is in use, given two trained models, the validation folds and a minimum improvement set by the clinic (Performance) Evidence: a one-page comparison memo and a model card per version whose numbers a reviewer reproduces from the repository

## Tools

- **Python environment and project manager:** uv, pip with venv
- **Notebook:** JupyterLab, marimo, a free hosted notebook service
- **Dataframes:** pandas, Polars
- **Classical machine learning library:** scikit-learn, statsmodels
- **Gradient-boosted trees:** LightGBM, XGBoost, CatBoost
- **Statistics and resampling:** SciPy, NumPy
- **Plotting:** Matplotlib, seaborn, Altair
- **Version control and repository host:** Git with GitHub, Git with GitLab

## Prerequisites

- FN-101 Python for Data and AI Work
- FN-103 Mathematics for Machine Learning: Vectors, Gradients and Probability
- FN-104 SQL and Data Wrangling
- FN-105 How Machine Learning and Language Models Work
- Writes Python functions and uses dataframes to filter, join and group a table
- Computes a mean, a variance and a conditional probability by hand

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

---

SDAIA Academy · AI Engineering Track · Machine Learning Foundations and Model Evaluation

Course version 2027.4.0 · engine 1.0.4 · built 2026-12-15 · commit 62c6381
