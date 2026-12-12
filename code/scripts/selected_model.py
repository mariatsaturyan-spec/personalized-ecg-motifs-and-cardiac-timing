"""Evaluate the paper's four-feature LR setting on valid-start motif distances."""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/selected_model"
FEATURES = ["local_near", "local_wave", "Delta_HR", "Delta_logRMSSD"]


def main():
    windows = pd.read_csv(ROOT / "results/wesad_windows/computed_features.csv")
    predictions = []
    for _, group in windows.groupby("Subject"):
        train = group[group.Split.eq("calibration")]
        test = group[group.Split.eq("test")]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=1000))
        model.fit(train[FEATURES], train.Label)
        score = model.predict_proba(test[FEATURES])[:, 1]
        predictions.append(test[["Subject","Start","End","Label"]].assign(Score=score, Prediction=(score >= .30).astype(int)))
    pred = pd.concat(predictions)
    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_csv(OUT / "predictions.csv", index=False)
    matrix = confusion_matrix(pred.Label, pred.Prediction, labels=[0,1])
    pd.DataFrame(matrix, index=["Baseline","Stress"], columns=["Called baseline","Called stress"]).to_csv(OUT / "confusion_matrix.csv")
    f1 = [f1_score(g.Label, g.Prediction) for _, g in pred.groupby("Subject")]
    print(f"Mean participant F1: {sum(f1) / len(f1):.4f}")


if __name__ == "__main__":
    main()
