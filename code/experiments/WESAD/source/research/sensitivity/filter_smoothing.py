"""Matched preprocessing sensitivity of the frozen calibration-selected WESAD model."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiment"))
from features import profiles

DATA = ROOT / "data"
RESULTS = ROOT / "sensitivity"
FS = 700
KEY = ["Subject", "Start"]
HRV = ["Delta_HR", "Delta_logRMSSD"]
FEATURES = ["nearest", "mean_waveform", *HRV]
METRICS = ["F1", "AUROC", "Balanced_accuracy", "MCC"]

def window_distances(signal, motifs, smooth_seconds):
    bank = np.vstack([motifs, motifs.mean(axis=0, keepdims=True)])
    matches = np.stack(list(profiles(signal, bank)))
    distances = [matches[:-1].min(axis=0), matches[-1]]
    return [
        pd.Series(np.pad(values, (0, len(signal)-len(values)), constant_values=np.nan))
        .rolling(smooth_seconds * FS, min_periods=1).mean().mean() / np.sqrt(bank.shape[1])
        for values in distances
    ]

def prepare_blocks(subject, timeline, limits, reference_start, positions, width):
    filters = butter(3, limits, fs=FS, btype="bandpass", output="sos")
    subject_tasks = timeline[timeline.Subject.eq(subject)].set_index("Condition")
    origins, blocks = {}, {}
    with np.load(ROOT / "work/historical_raw" / f"{subject}.npz") as raw:
        for label, task in [(0, "Baseline"), (1, "Stress")]:
            row = subject_tasks.loc[task]
            origins[label] = round(row.Start_Min * 60 * FS)
            end = round(row.End_Min * 60 * FS)
            block = raw[task.lower()]
            if len(block) != end - origins[label]:
                raise ValueError(f"Unmatched raw ECG and timeline for {subject} {task}.")
            blocks[label] = sosfiltfilt(filters, block)

    left = reference_start - origins[0]
    ref = blocks[0][left:left + 5 * 60 * FS]
    assert len(ref) == 5 * 60 * FS
    center, scale = ref.mean(), ref.std()
    blocks = {label: (block-center)/scale for label, block in blocks.items()}
    ref = blocks[0][left:left + 5 * 60 * FS]
    motifs = np.stack([ref[int(i):int(i)+width] for i in positions])
    return origins, blocks, motifs

def evaluate(features):
    output = []
    for (name, subject), group in features.groupby(["Setting", "Subject"]):
        calibration = group[group.Split.eq("calibration")]
        test = group[group.Split.eq("test")].sort_values("Start")
        assert len(calibration) == 32
        model = make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=1000))
        model.fit(calibration[FEATURES], calibration.Label)
        probability = model.predict_proba(test[FEATURES])[:, 1]
        prediction = probability >= 0.30
        output.append({
            "Setting": name, "Subject": subject, "Test_windows": len(test),
            "F1": f1_score(test.Label, prediction, zero_division=0),
            "AUROC": roc_auc_score(test.Label, probability),
            "Balanced_accuracy": balanced_accuracy_score(test.Label, prediction),
            "MCC": matthews_corrcoef(test.Label, prediction),
        })
    return pd.DataFrame(output)

def main():
    inputs = pd.read_csv(DATA / "mp_hrv_combined_features.csv")
    reference = pd.read_csv(DATA / "reference.csv").set_index("subject")
    timeline = pd.read_csv(DATA / "condition_timeline.csv")
    records = []
    for subject, rows in inputs.groupby("Subject"):
        continuous = np.load(DATA / "processed_ecg" / f"{subject}_ecg.npy", mmap_mode="r")
        with np.load(DATA / "zhanna_comparisons/v3_fair_30second" / f"{subject}_motifs.npz") as bank:
            motifs, starts = bank["motifs"], bank["positions"]
        ref_start = int(reference.loc[subject, "start_sample"])
        width = motifs.shape[1]
        np.testing.assert_allclose(motifs, np.stack([
            continuous[ref_start+int(i):ref_start+int(i)+width] for i in starts
        ]), atol=1e-9)
        for duration in [3, 7]:
            for row in rows.itertuples():
                record = row._asdict()
                record.update(zip(FEATURES[:2], window_distances(
                    continuous[row.Start:row.End], motifs, duration)))
                records.append(dict(record, Setting=f"Continuous ECG, {duration}s smoothing"))
        for limits in [(0.5, 45), (0.1, 46)]:
            origins, blocks, filtered_motifs = prepare_blocks(
                subject, timeline, limits, ref_start, starts, width
            )
            for row in rows.itertuples():
                origin = origins[row.Label]
                signal = blocks[row.Label][row.Start-origin:row.End-origin]
                assert len(signal) == 30 * FS
                record = row._asdict()
                record.update(zip(FEATURES[:2], window_distances(signal, filtered_motifs, 3)))
                records.append(dict(record, Setting=f"Raw blocks, {limits[0]}–{limits[1]} Hz"))
        print(subject, flush=True)

    features = pd.DataFrame(records).drop(columns=["Index"])
    assert not features.duplicated(["Setting", *KEY]).any()
    assert features.groupby("Setting").size().eq(1057).all()
    saved = pd.read_csv(ROOT / "final_sweep/isolated_inputs.csv")
    reproduced = features[features.Setting.eq("Continuous ECG, 3s smoothing")]
    check = reproduced.merge(saved[KEY + ["local_near", "local_wave"]], on=KEY, validate="1:1")
    np.testing.assert_allclose(check[["nearest", "mean_waveform"]],
                               check[["local_near", "local_wave"]], atol=1e-10)

    scores = evaluate(features)
    assert scores.groupby("Setting").Test_windows.sum().eq(577).all()
    summary = scores.groupby("Setting")[METRICS].mean()
    rng = np.random.default_rng(42)
    paired = []
    for comparison, control, alternative in [
        ("Smoothing: 7s minus 3s", "Continuous ECG, 3s smoothing", "Continuous ECG, 7s smoothing"),
        ("Filter: 0.1–46 minus 0.5–45 Hz", "Raw blocks, 0.5–45 Hz", "Raw blocks, 0.1–46 Hz"),
    ]:
        a = scores[scores.Setting.eq(control)].set_index("Subject")
        b = scores[scores.Setting.eq(alternative)].set_index("Subject")
        for metric in METRICS:
            change = (b[metric] - a[metric]).to_numpy()
            draw = change[rng.integers(len(change), size=(10000, len(change)))].mean(axis=1)
            paired.append(dict(Comparison=comparison, Metric=metric, Mean_change=change.mean(),
                               CI_low=np.quantile(draw, .025), CI_high=np.quantile(draw, .975),
                               Improved=int((change > 1e-12).sum()),
                               Worsened=int((change < -1e-12).sum()),
                               Tied=int((np.abs(change)<=1e-12).sum())))
    scores.to_csv(RESULTS / "preprocessing_by_participant.csv",index=False)
    summary.to_csv(RESULTS / "preprocessing_summary.csv")
    pd.DataFrame(paired).to_csv(RESULTS / "preprocessing_paired.csv",index=False)
    print(summary.round(6).to_string(), flush=True)
    print(pd.DataFrame(paired).round(6).to_string(index=False), flush=True)

if __name__ == "__main__":
    main()
