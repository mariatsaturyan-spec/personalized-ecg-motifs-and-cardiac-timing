# Evaluating the Contribution of Personalized ECG Motifs Beyond Cardiac Timing Features for Stress Detection

Does a person's ECG waveform help identify stress once heart rate and beat-to-beat variability are already known? I tested this on WESAD by comparing each participant's ECG with five recurring patterns (motifs) from their own baseline. I then tested how well a model trained on WESAD transferred to office work in SWELL-KW.

On WESAD, heart rate and log-RMSSD alone gave a mean stress F1 of 0.880. Adding sliding-motif distance brought it to 0.907. Eight participants improved, three declined, and four stayed the same. The paired confidence interval for the mean gain included zero.

[Read the paper](paper/paper.pdf) · [Open the saved results](paper/results/) · [Get the data and input paths](data/README_data.md)

## What’s in the repository?

- [code/](code/) contains the notebooks for extracting ECG features, testing reference quality, and locating changes in a recording. The [Python scripts](code/scripts/) produce the classification results. [Earlier experiments](code/experiments/) are kept separately.
- [data/README_data.md](data/README_data.md) links to the datasets and the saved feature download. It lists the inputs for each table.
- [paper/](paper/) contains the PDF, LaTeX source, figures, and the five result files listed below.

## The WESAD comparison

The main comparison uses chest ECG from 15 participants, recorded at 700 Hz. The first five minutes of baseline ECG provided each person's reference. For the sliding-motif feature, I compared 1.5-second ECG snippets with that reference. Each classifier prediction covers a 30-second window.

Each participant had 16 baseline and 16 stress windows for calibration. The test set contained 341 baseline and 236 stress windows. Table I compares feature sets on those same windows using participant-specific logistic regression with `C=1` and a cutoff of 0.50. Scores in Table I are averaged across participants.

## Find a result from the paper

| Paper | Analysis | Saved CSV | Code |
|---|---|---|---|
| Table I | WESAD feature comparison | [table_1_wesad_features.csv](paper/results/table_1_wesad_features.csv) | [fixed_models.py](code/scripts/fixed_models.py) |
| Table II | Noise added to the motif reference | [table_2_reference_noise.csv](paper/results/table_2_reference_noise.csv) | [noisy_reference_fixed.py](code/scripts/noisy_reference_fixed.py) |
| Table III | SWELL time-pressure comparison | [table_3_swell_transfer.csv](paper/results/table_3_swell_transfer.csv) | [swell_comparison.py](code/scripts/swell_comparison.py) |
| Table IV | FLUSS and heart-rate change points | [table_4_change_points.csv](paper/results/table_4_change_points.csv) | [fluss_extended.ipynb](code/fluss_extended.ipynb) |
| Section III.B | Selected WESAD model: confusion matrix | [selected_model_confusion_matrix.csv](paper/results/selected_model_confusion_matrix.csv) | [selected_model.py](code/scripts/selected_model.py) |

The SWELL CSV also includes the interruptions task. The fifth CSV contains the counts reported in Section III.B.

## Run an analysis

1. Open the repository folder containing `requirements.txt`. With Python 3.11 or 3.12, install the packages using `python -m pip install -r requirements.txt`.
2. For Tables I and III and the Section III.B confusion matrix, download the saved features and copy the listed CSVs to their matching paths. Tables II and IV also need processed ECG from the full submission. Table II additionally needs the noise arrays. [Download and file guide](data/README_data.md)
3. Run the analysis you want from the repository folder.

| Result | How to run it |
|---|---|
| Table I | `python code/scripts/fixed_models.py` |
| Table II | `python code/scripts/noisy_reference_fixed.py` |
| Table III | `python code/scripts/swell_comparison.py` |
| Table IV | Open [fluss_extended.ipynb](code/fluss_extended.ipynb) and run the cells in order. |
| Section III.B confusion matrix | `python code/scripts/selected_model.py` |

New outputs go to `results/` at the repository root. The copies linked above are the ones used in the paper.

To rebuild the WESAD features, start with [wesad_windows.ipynb](code/wesad_windows.ipynb) for sliding motifs and [beat_aligned.ipynb](code/beat_aligned.ipynb) for R-peak-aligned motifs. For SWELL, use [swell_transfer.ipynb](code/swell_transfer.ipynb). Set `ECG_PROJECT` to the repository folder if needed. Some motif notebooks need a C++ compiler with OpenMP. Older experimental notebooks retain their original Colab paths.

## Reading the WESAD outputs

Table I uses fixed logistic regression with `C=1` and a cutoff of 0.50. The four-feature model in Section III.B used `C=10` and a cutoff of 0.30. Its earlier padded-distance run gave mean F1 of 0.9235. Refitting those settings with valid snippet starts gave 0.9275.

In the separate valid-start grid, the three- and four-feature models tied on the validation metrics. The row marked “valid-start calibration winner” in `selected_results.csv` is the three-feature model (test F1 0.9288). The “Exploratory test-set maximum” row is a retrospective comparison. The amusement and meditation calls in `other_activity_predictions.csv` use a separate three-feature model with `C=1` and cutoff 0.50.
## Reading the WESAD outputs

Table I uses fixed logistic regression with `C=1` and a cutoff of 0.50. The four-feature model in Section III.B used `C=10` and a cutoff of 0.30. Its earlier padded-distance run gave mean F1 of 0.9235. Refitting those settings with valid snippet starts gave 0.9275.

In the separate valid-start grid, the three- and four-feature models tied on the validation metrics. The row marked “valid-start calibration winner” in `selected_results.csv` is the three-feature model (test F1 0.9288). The “Exploratory test-set maximum” row is a retrospective comparison. The amusement and meditation calls in `other_activity_predictions.csv` use a separate three-feature model with `C=1` and cutoff 0.50.
## Reading the WESAD outputs

Table I uses fixed logistic regression with `C=1` and a cutoff of 0.50. The four-feature model in Section III.B used `C=10` and a cutoff of 0.30. Its earlier padded-distance run gave mean F1 of 0.9235. Refitting those settings with valid snippet starts gave 0.9275.

In the separate valid-start grid, the three- and four-feature models tied on the validation metrics. The row marked “valid-start calibration winner” in `selected_results.csv` is the three-feature model (test F1 0.9288). The “Exploratory test-set maximum” row is a retrospective comparison. The amusement and meditation calls in `other_activity_predictions.csv` use a separate three-feature model with `C=1` and cutoff 0.50.
