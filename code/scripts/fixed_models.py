"""Participant-specific logistic regression for the fixed WESAD comparison."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
TIMING = ["Delta_HR", "Delta_logRMSSD"]
MODELS = {
    "Always stress": [],
    "Heart rate": ["Delta_HR"],
    "Timing": TIMING,
    "Sliding motifs": ["local_near"],
    "Sliding motifs + timing": ["local_near", *TIMING],
    "Beat-aligned motifs": ["Beat_aligned_MP"],
    "Beat-aligned motifs + timing": ["Beat_aligned_MP", *TIMING],
}
KEY = ["Subject", "Split", "Label", "Start", "End"]


def main():
    windows = pd.read_csv(ROOT / "results/wesad_windows/computed_features.csv")
    beats = pd.read_csv(ROOT / "data/WESAD/beat_aligned_matrix_profile/window_features.csv")
    data = windows.merge(beats[KEY + ["Beat_aligned_MP"]], on=KEY, validate="one_to_one")
    assert len(data) == len(windows) == len(beats) == 1057
    rows, correlations, predictions = [], [], []
    for person, group in data.groupby("Subject"):
        train = group[group.Split.eq("calibration")]
        test = group[group.Split.eq("test")]
        correlations.append((person, test.local_near.corr(test.Delta_HR)))
        for name, columns in MODELS.items():
            if columns:
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
                model.fit(train[columns], train.Label)
                score = model.predict_proba(test[columns])[:, 1]
            else:
                score = np.ones(len(test))
            pred = score >= 0.5
            predictions.append(test[KEY].assign(Model=name, Score=score, Prediction=pred.astype(int)))
            rows.append((person, name, f1_score(test.Label, pred, zero_division=0),
                         roc_auc_score(test.Label, score), balanced_accuracy_score(test.Label, pred),
                         matthews_corrcoef(test.Label, pred)))
    out = ROOT / "results/fixed_models"
    out.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(rows, columns=["Subject", "Model", "F1", "AUROC", "BA", "MCC"])
    metrics.to_csv(out / "participants.csv", index=False)
    pd.concat(predictions).to_csv(out / "predictions.csv", index=False)
    summary = metrics.groupby("Model")[["F1", "AUROC", "BA", "MCC"]].agg(["mean", "std"]).loc[list(MODELS)]
    summary.to_csv(out / "table_I.csv")
    pd.DataFrame(correlations, columns=["Subject", "Pearson_r"]).to_csv(out / "hr_distance_correlations.csv", index=False)
    differences = []
    for name, metric in [("Sliding motifs + timing", "F1"), ("Beat-aligned motifs + timing", "AUROC")]:
        scores = metrics.pivot(index="Subject", columns="Model", values=metric)
        diff = (scores[name] - scores["Timing"]).to_numpy()
        draws = np.random.default_rng(42).choice(diff, size=(10000, len(diff)), replace=True).mean(axis=1)
        low, high = np.quantile(draws, [.025, .975])
        differences.append((name, metric, diff.mean(), low, high, (diff > 0).sum(), (diff < 0).sum(), (diff == 0).sum()))
    pd.DataFrame(differences, columns=["Model", "Metric", "Mean_gain", "CI_low", "CI_high", "Improved", "Declined", "Tied"]).to_csv(out / "paired_vs_timing.csv", index=False)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
