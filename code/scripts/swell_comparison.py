"""Frozen WESAD scores and leave-one-participant-out SWELL logistic regression."""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
FEATURES = {"MP": ["nearest"], "HR + log-RMSSD": ["Delta_HR", "Delta_logRMSSD"],
            "MP + HR + log-RMSSD": ["nearest", "Delta_HR", "Delta_logRMSSD"]}


def main():
    frame = pd.read_csv(ROOT / "data/SWELL/swell_window_scores.csv")
    rows = []
    for task in ["time_pressure", "interruptions"]:
        subset = frame[frame.condition.isin(["neutral", task])].copy()
        subset["label"] = subset.condition.eq(task)
        subset = subset.groupby("participant").filter(lambda g: g.label.nunique() == 2)
        for person, test in subset.groupby("participant"):
            train = subset[subset.participant != person]
            for model, cols in FEATURES.items():
                classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
                classifier.fit(train[cols], train.label)
                for source, scores in [("WESAD frozen", test[model]), ("SWELL trained", classifier.predict_proba(test[cols])[:, 1])]:
                    pred = scores >= .5
                    rows.append((task, person, model, source, len(test), f1_score(test.label, pred, zero_division=0),
                                 balanced_accuracy_score(test.label, pred), roc_auc_score(test.label, scores),
                                 matthews_corrcoef(test.label, pred)))
    scores = pd.DataFrame(rows, columns=["Task", "Participant", "Model", "Training", "Windows", "F1", "BA", "AUROC", "MCC"])
    out = ROOT / "results/swell_comparison"
    out.mkdir(exist_ok=True, parents=True)
    scores.to_csv(out / "by_participant.csv", index=False)
    summary = scores.groupby(["Task", "Training", "Model"]).agg(
        participants=("Participant", "size"), windows=("Windows", "sum"),
        F1=("F1","mean"), BA=("BA","mean"), AUROC=("AUROC","mean"), MCC=("MCC","mean"))
    summary.to_csv(out / "summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
