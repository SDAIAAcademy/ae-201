# Machine Learning Foundations and Model Evaluation: labs

Hands-on notebooks for the SDAIA Academy course **AE-201 Machine Learning Foundations and Model Evaluation**. Every lab works on **Rayhan Family Clinics**, a fictional network of twelve family clinics, and on **Hadir**, the model that ranks tomorrow's appointments by the risk of a no-show. The 60,000 appointments are synthetic: no row describes a real person. They are modelled on health appointments, so the labs handle them as if they were sensitive.

A laptop processor or a Colab CPU runtime is enough. No lab calls a hosted model, needs a key or downloads a model.

## Quick start

**Google Colab.** Open a notebook from the course page; its first cell clones this repository and installs `requirements-colab.txt`.

**Locally.**
```bash
git clone https://github.com/SDAIAAcademy/ae-201
cd ae-201/labs
uv sync --locked               # creates the environment from pyproject.toml; uv.lock pins every version
uv run jupyter lab
```

**Before Day 1** work through `00_prework_dataframes.ipynb` (about two hours): filtering, grouping, joining and plotting on the appointments, with ten self-check questions. Then run `00_setup_check.ipynb`: it imports every library, reads the data and prints eight check marks.

## Notebooks

| Day | Session | Notebook | AI policy |
|---|---|---|---|
| 0 | Pre-work | [`00_prework_dataframes.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/00_prework_dataframes.ipynb) | AI-tutor |
| 0 | Setup | [`00_setup_check.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/00_setup_check.ipynb) | |
| 1 | A prediction is a decision: framing and task choice | [`D1_1_frame.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_1_frame.ipynb) | AI-tutor |
| 1 | Baselines before models | [`D1_2_baselines.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_2_baselines.ipynb) | AI-tutor |
| 1 | Features in a pipeline | [`D1_3_pipeline.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_3_pipeline.ipynb) | **AI-off** |
| 1 | Time, history and one implementation | [`D1_4_history.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D1_4_history.ipynb) | AI-tutor |
| 2 | Linear models and regularisation | [`D2_1_regularisation.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_1_regularisation.ipynb) | AI-tutor |
| 2 | Boosted trees and an honest search | [`D2_2_boosting_search.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_2_boosting_search.ipynb) | AI-tutor |
| 2 | The validation scheme decides the score | [`D2_3_validation_schemes.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_3_validation_schemes.ipynb) | **AI-off** |
| 2 | Hunting leakage | [`D2_4_leakage.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D2_4_leakage.ipynb) | AI-tutor |
| 3 | Metrics that match the decision | [`D3_1_metrics.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_1_metrics.ipynb) | **AI-off** |
| 3 | Calibration by bands and thresholds | [`D3_2_calibration_threshold.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_2_calibration_threshold.ipynb) | AI-tutor |
| 3 | Errors by slice, and one fix | [`D3_3_slices.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_3_slices.ipynb) | AI-tutor |
| 3 | Labels you can trust | [`D3_4_label_quality.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D3_4_label_quality.ipynb) | AI-tutor |
| 4 | Is the challenger better | [`D4_1_paired_bootstrap.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_1_paired_bootstrap.ipynb) | AI-tutor |
| 4 | Automated and pretrained challengers on equal terms | [`D4_2_challenger.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_2_challenger.ipynb) | AI-tutor |
| 4 | Champion and challenger in use | [`D4_3_mirrored.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_3_mirrored.ipynb) | AI-tutor |
| 4 | Reproducible results, a review and a model card | [`D4_4_reproduce_model_card.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/ae-201/blob/main/labs/D4_4_reproduce_model_card.ipynb) | AI-tutor |

**AI-tutor** means an assistant may explain a call or an error; the reasoning and the written answers are yours. **AI-off** applies to the first attempt of the core step of each of Days 1 to 3: the pipeline, the choice of split and the metrics by hand. The capstone is AI-full and defended live.

## How a lab works

- Every lab starts from a **supplied reference state**: the data in `data/` and the helper `rayhan.py` (`import rayhan as U`). No lab needs the output of an earlier one. Days 3 and 4 read supplied predictions (`data/validation_predictions.csv.gz`, `data/fold_predictions.csv.gz`) and two supplied files (`data/label_audit.csv`, `data/vendor_scores.csv`).
- Exercises are marked **✏️ Exercise** and raise `NotImplementedError` until you fill them in. The cell after each one falls back on a reference result from `data/reference/`, says that it did, and the rest of the notebook runs.
- Cells print self-checks (✅ or ❌) on your results.
- Each lab writes its evidence (a table, a note, a plot) to `artifacts/`, which git ignores.
- Complete versions are in `solutions/`, with the trainer's key `solutions/answer_key.md`.

## Quick mode

Four labs train many models and take several minutes on a laptop in full mode: 2.2, 2.3, 3.3 and 4.2; Lab 4.4 runs the whole script four times. Set `AE201_QUICK=1` before starting Jupyter (in Colab: `%env AE201_QUICK=1` in the first cell, before the import) to use one patient in three and smaller models. The patterns are the same; the numbers differ from the slides, which quote full mode. Lab 3.3 reads every row in quick mode too: it studies one clinic of twelve, which a third of the patients cannot show.

| Setting | Default | Effect |
|---|---|---|
| `AE201_QUICK` | `0` | `1`: one patient in three, fewer trees, fewer bootstrap resamples |
| `AE201_STRICT` | `0` | `1`: a failed self-check stops the run (used when the solutions are tested) |

## Data

| File | What it is |
|---|---|
| `data/appointments.csv.gz` | 60,000 synthetic appointments, 12,164 patients, 24 months; written by `prepare_data.py` with a fixed seed |
| `data/columns.csv` | The data dictionary: each column, its meaning and when it is recorded |
| `data/cost_table.json` | The reminder-call desk's costs, capacity and minimum effect |
| `data/validation_tasks.json` | The five task descriptions of Lab 2.3 |
| `data/validation_predictions.csv.gz` | Probabilities of the course's models on months 17 to 20 |
| `data/fold_predictions.csv.gz` | Out-of-fold probabilities of baseline and challenger on the five folds |
| `data/label_audit.csv` | 600 audited appointments of months 17 to 20 (50 per clinic): the reconstructed event, the recorded label, two coders under the old and the written guideline, and the adjudicated label (Lab 3.4); written by `_tools/make_audit_vendor.py` |
| `data/vendor_scores.csv` | A fictional vendor's pretrained no-show scores for months 17 to 20 (Lab 4.2); written by `_tools/make_audit_vendor.py` |
| `data/reference/` | Reference results the notebooks fall back on; `validation_tasks_key.json` is the key of Lab 2.3, task 5: open it after your own attempt |

Months 1 to 20 are the development months. Months 21 to 24 are the test set: `reproduce.py --test` opens them, once, in Lab 4.4.

`uv run --locked python prepare_data.py` rebuilds the data, `uv run --locked python _tools/make_reference.py` the supplied predictions and `uv run --locked python _tools/make_audit_vendor.py` the audit and vendor files; all are deterministic. `_tools/slide_figures.py` prints the figures of the slides that no lab computes.

## Reproduce the headline results

```bash
uv run --locked python reproduce.py                  # rule, logistic regression, boosted trees on five folds
uv run --locked python reproduce.py --test           # also the test months
uv run --locked python reproduce.py --save artifacts/hadir.joblib
```

## Capstone and follow-up

- `capstone/README.md`: the brief, the rubric and the three supplied datasets (`capstone/datasets.json`); `capstone/TEMPLATE_README.md` is the README your repository must contain; `capstone/starter.py` loads a dataset and prints its first facts.
- `followup/README.md`: the task for the two weeks after the course, a comparison memo on a public dataset, with `followup/MEMO_TEMPLATE.md`.

## For authors

The notebooks are generated from the percent-format sources in `_src/` by `_tools/py2nb.py` (`uv run python _tools/py2nb.py` from `labs/`), which also writes the solutions to `solutions/`. Edit the sources, not the notebooks.
