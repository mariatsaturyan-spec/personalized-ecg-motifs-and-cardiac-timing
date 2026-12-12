"""Ten-second timing and template gates from the project Orphanidou notebook."""
import numpy as np
import pandas as pd
from ecgdetectors import Detectors
from motifs import BASE,FS
WINDOW=10*FS
gates=pd.read_csv(BASE/"noise_robustness/original_sqi_noise_windows.csv")
detector = Detectors(FS)

def standardize(waveform):
    sd = waveform.std(axis=-1, keepdims=True)
    return (waveform - waveform.mean(axis=-1, keepdims=True)) / np.maximum(sd, 1e-10)

def spectral_mask(subject, condition, length):
    decisions = gates.loc[
        gates.Subject.eq(subject) & gates.Recording.str.lower().eq(condition.lower())
    ].sort_values("Window_Start_Seconds")
    expected = np.arange(0, length // FS, 30)
    if not np.array_equal(decisions.Window_Start_Seconds.to_numpy(), expected):
        raise ValueError(f"Spectral decision timestamps do not cover {subject} / {condition}.")
    flags = decisions.SQI_Pass.astype(str).str.lower()
    if not flags.isin(("true", "false", "1", "0")).all():
        raise ValueError(f"Unrecognized SQI flags for {subject} / {condition}.")
    return np.repeat(flags.isin(("true", "1")).to_numpy(), 3)

def template_correlation(signal, start, stop, peaks, rr):
    width = int(round(np.median(rr) * FS))
    if width < 2:
        return np.nan
    left = width // 2
    starts = peaks - left
    starts = starts[(starts >= start) & (starts + width <= stop)]
    if len(starts) < 3:
        return np.nan
    beats = np.stack([signal[i:i + width] for i in starts])
    template = beats.mean(axis=0)
    valid = beats.std(axis=1) > 1e-10
    if valid.sum() < 3 or template.std() <= 1e-10:
        return np.nan
    return float(np.mean(standardize(beats[valid]) * standardize(template)))

def quality_windows(subject, condition, signal):
    if signal.shape != (5 * 60 * FS,) or not np.isfinite(signal).all():
        raise ValueError(f"Expected five minutes of finite ECG for {subject} / {condition}.")
    peaks = np.unique(np.asarray(detector.hamilton_detector(signal), dtype=int))
    spectral = spectral_mask(subject, condition, len(signal))
    rows = []
    for i, start in enumerate(range(0, len(signal), WINDOW)):
        stop = start + WINDOW
        local = peaks[(peaks >= start) & (peaks < stop)]
        rr = np.diff(local) / FS
        hr = 60 / rr.mean() if len(rr) else np.nan
        gap = rr.max() if len(rr) else np.nan
        ratio = gap / rr.min() if len(rr) else np.nan

        if len(local) < 3:
            timing_failure = "too_few_beats"
        elif not 40 <= hr <= 180:
            timing_failure = "heart_rate_range"
        elif gap >= 3:
            timing_failure = "long_gap"
        elif ratio >= 2.2:
            timing_failure = "rr_ratio"
        else:
            timing_failure = "pass"

        timing_ok = timing_failure == "pass"
        corr = template_correlation(signal, start, stop, local, rr) if timing_ok else np.nan
        full_failure = timing_failure
        if timing_ok and not np.isfinite(corr):
            full_failure = "insufficient_template_beats"
        elif timing_ok and corr < .66:
            full_failure = "template_correlation"

        rows.append({
            "subject": subject, "condition": condition, "start_seconds": start / FS,
            "beats": len(local), "rate_bpm": hr, "max_gap_seconds": gap, "rr_ratio": ratio,
            "template_correlation": corr, "spectral_pass": spectral[i],
            "timing_pass": timing_ok, "full_pass": full_failure == "pass",
            "first_timing_failure": timing_failure, "first_full_failure": full_failure,
        })
    return pd.DataFrame(rows)
