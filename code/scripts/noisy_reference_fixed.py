"""Score noisy WESAD motif references with the fixed Table I classifier."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import oaconvolve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[2]
FEATURES = ["local_near", "Delta_HR", "Delta_logRMSSD"]
ARTIFACTS = ("bw", "ma", "em")
SNRS = (20, 10, 0)


def distance_feature(signal, motifs):
    x = np.asarray(signal, dtype=np.float64)
    x = x - x.mean()
    width = motifs.shape[1]
    sums = np.r_[0.0, np.cumsum(x)]
    squares = np.r_[0.0, np.cumsum(x * x)]
    mean = (sums[width:] - sums[:-width]) / width
    energy = squares[width:] - squares[:-width] - width * mean * mean
    if np.any(energy <= 1e-12):
        raise ValueError("Invalid or constant ECG subsequence")
    inv = 1 / np.sqrt(energy)
    profiles = []
    for motif in motifs:
        q = motif - motif.mean()
        corr = oaconvolve(x, q[::-1], mode="valid") * inv / np.linalg.norm(q)
        profiles.append(np.sqrt(2 * np.maximum(0, 1 - np.minimum(corr, 1))))
    nearest = np.min(profiles, axis=0)
    return pd.Series(nearest).rolling(2100, min_periods=1).mean().mean()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--noise-dir", type=Path, default=PROJECT / "data/WESAD/noise_robustness")
    parser.add_argument("--output", type=Path, default=PROJECT / "results/noisy_reference_fixed")
    args = parser.parse_args()
    data = PROJECT / "data/WESAD"
    windows = pd.read_csv(PROJECT / "results/wesad_windows/computed_features.csv")
    references = pd.read_csv(data / "reference.csv").set_index("subject")
    rows = []
    for person, group in windows.groupby("Subject"):
        train = group[group.Split.eq("calibration")]
        test = group[group.Split.eq("test")]
        ecg = np.load(data / "processed_ecg" / f"{person}_ecg.npy", mmap_mode="r")
        with np.load(data / "zhanna_comparisons/v3_fair_30second" / f"{person}_motifs.npz") as saved:
            clean, positions = saved["motifs"], saved["positions"]
        ref = references.loc[person]
        clean_ref = ecg[int(ref.start_sample):int(ref.end_sample)]
        indices = positions[:, None] + np.arange(clean.shape[1])
        np.testing.assert_array_equal(clean_ref[indices], clean)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
        model.fit(train[FEATURES], train.Label)
        segments = [ecg[row.Start:row.End] for row in test.itertuples()]

        def score(snr, artifact, motifs):
            features = test[FEATURES].copy()
            features["local_near"] = [distance_feature(segment, motifs) for segment in segments]
            if artifact == "none":
                np.testing.assert_allclose(features.local_near, test.local_near, rtol=1e-8, atol=1e-10)
            probabilities = model.predict_proba(features)[:, 1]
            rows.append((person, snr, artifact, f1_score(test.Label, probabilities >= .5),
                         roc_auc_score(test.Label, probabilities)))

        score("Clean", "none", clean)
        for snr in SNRS:
            for artifact in ARTIFACTS:
                noisy = np.load(args.noise_dir / f"{person}_{artifact}_{snr}dB.npy").ravel()
                if noisy.size != clean_ref.size:
                    raise ValueError(f"Reference length mismatch for {person}, {artifact}, {snr} dB")
                score(f"{snr} dB", artifact, noisy[indices])
    details = pd.DataFrame(rows, columns=["Subject", "Reference", "Artifact", "F1", "AUROC"])
    assert len(details) == 150
    per_person = details.groupby(["Reference", "Subject"])[["F1", "AUROC"]].mean()
    summary = per_person.groupby("Reference").agg(["mean", "std"]).loc[
        ["Clean", *[f"{snr} dB" for snr in SNRS]]
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    details.to_csv(args.output / "by_artifact.csv", index=False)
    per_person.to_csv(args.output / "by_participant.csv")
    summary.to_csv(args.output / "summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
