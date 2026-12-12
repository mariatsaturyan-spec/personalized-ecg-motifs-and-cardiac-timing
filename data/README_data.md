# Data

- [WESAD](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html) provides the original dataset. I used the chest ECG and activity labels from 15 participants. WESAD ECG was sampled at 700 Hz.
- [SWELL-KW](https://doi.org/10.17026/dans-x55-69zp) provides the office-work recordings. I used channel 6 from the raw physiology archive and compared neutral work with time pressure or interruptions.
- [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/) provides the baseline-wander, muscle-artifact, and electrode-motion noise sources.

## Files needed for reruns

[Download the saved ECG features and split files (Google Drive)](https://drive.google.com/file/d/1aCKJNahhOzWc1qn2aJ48kliN74udtzj3/view?usp=sharing).

Use the feature archive containing `ECG_Project/FEATURE_VERSION.txt`. Its WESAD sliding distances use the per-sample RMS scale in the paper. Earlier downloads lack this version file.

Use the feature archive containing `ECG_Project/FEATURE_VERSION.txt`. Its WESAD sliding distances use the per-sample RMS scale in the paper. Earlier downloads lack this version file.

Use the feature archive containing `ECG_Project/FEATURE_VERSION.txt`. Its WESAD sliding distances use the per-sample RMS scale in the paper. Earlier downloads lack this version file.

Unzip the feature download and open `ECG_Project/`. Copy the files for your analysis into the same relative paths in the GitHub project. Tables I and III and the Section III.B confusion matrix can be rerun from this download alone.

| Result | Inputs |
|---|---|
| Table I — WESAD feature comparison | `results/wesad_windows/computed_features.csv` and `data/WESAD/beat_aligned_matrix_profile/window_features.csv`. |
| Table II — Noise in the reference | The same `computed_features.csv`, plus `data/WESAD/reference.csv` and the saved motifs in `data/WESAD/zhanna_comparisons/v3_fair_30second/`. From the full submission, also copy the ECG arrays in `data/WESAD/processed_ecg/` and noise arrays in `data/WESAD/noise_robustness/`. |
| Table III — SWELL transfer | `data/SWELL/swell_window_scores.csv`. This contains the window features and frozen-model scores for the time-pressure and interruptions comparisons. |
| Table IV — Change points | From the feature download, copy `data/WESAD/windows.csv` and the R-peak arrays in `data/WESAD/rpeaks/`. From the full submission, copy the participant ECG arrays in `data/WESAD/processed_ecg/`. The condition times are already in the FLUSS notebook. |
| Section III.B — Selected model | `results/wesad_windows/computed_features.csv`. |

## Rebuilding the features

The six main notebooks look for `data/WESAD/windows.csv` to locate the project folder. The opening cells of `code/wesad_windows.ipynb` and `code/beat_aligned.ipynb` identify the ECG, R peaks, and motifs they use. Earlier WESAD preprocessing code is in `code/experiments/WESAD/`. To rebuild SWELL features, use `code/swell_transfer.ipynb` with the raw physiology ZIP and work intervals. The original datasets are linked at the top of this page.
