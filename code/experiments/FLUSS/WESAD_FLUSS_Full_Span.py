"""One offline FLUSS boundary per continuous baseline-to-stress recording."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FS = 700
M = 1050
EDGE_S = 7.5
HIT_S = 30


def profile_index(signal, hop):
    """Exact z-normalized nearest neighbors on a grid of native ECG subsequences."""
    if not np.isfinite(signal).all():
        raise ValueError("Nonfinite ECG samples")
    snippets = np.lib.stride_tricks.sliding_window_view(signal, M)
    snippets = np.array(snippets[::hop], dtype=np.float32, order='C', copy=True)
    snippets -= snippets.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(snippets, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Constant ECG subsequence in the search grid")
    snippets /= norms
    n = len(snippets)
    indices = np.full(n, -1)
    best = np.full(n, -np.inf, dtype=np.float32)
    block = 512
    exclusion = int(np.ceil(M / 4)) // hop
    for a in range(0, n, block):
        b = min(a + block, n)
        scores = snippets[a:b] @ snippets[a:].T
        left = np.arange(b - a)
        # Earlier blocks already evaluated these pairs in the opposite direction.
        for row in left:
            scores[row, :row + exclusion + 1] = -np.inf
        j = scores.argmax(axis=1)
        values = scores[left, j]
        update = values > best[a:b]
        best[a:b][update] = values[update]
        indices[a:b][update] = a + j[update]
        right = np.arange(n - a)
        i = scores.argmax(axis=0)
        values = scores[i, right]
        update = values > best[a:]
        best[a:][update] = values[update]
        indices[a:][update] = a + i[update]
    assert np.all(np.abs(indices - np.arange(n)) > exclusion) and np.all(indices >= 0)
    return indices


def corrected_arc_curve(neighbors, hop):
    """Bidirectional FLUSS CAC with the analytical uniform-neighbor ideal arc."""
    index = np.arange(len(neighbors))
    lower = np.minimum(index, neighbors)
    upper = np.maximum(index, neighbors)
    raw = (np.bincount(lower, minlength=len(index)) -
           np.bincount(upper, minlength=len(index))).cumsum()
    left = index + 1
    ideal = 2 * left * (len(index) - left) / len(index)
    cac = np.minimum(1, np.divide(raw, ideal, out=np.ones_like(ideal), where=ideal > 0))
    edge = round(EDGE_S * FS / hop)
    cac[:edge] = 1
    cac[-edge:] = 1
    return cac, edge


def eligible_spans(timeline):
    for subject, phases in timeline.groupby('Subject'):
        baseline = phases.loc[phases.Condition.eq('Baseline')].iloc[0]
        stress = phases.loc[phases.Condition.eq('Stress')].iloc[0]
        between = phases.Start_Min.between(baseline.End_Min, stress.Start_Min, inclusive='left')
        if baseline.End_Min <= stress.Start_Min and not phases.loc[between, 'Condition'].eq('Amusement').any():
            samples = np.rint(np.array([baseline.Start_Min, baseline.End_Min,
                                        stress.Start_Min, stress.End_Min]) * 60 * FS).astype(int)
            yield subject, samples


def run(data, out, hops):
    timeline = pd.read_csv(data / 'condition_timeline.csv')
    spans = sorted(eligible_spans(timeline), key=lambda item: int(item[0][1:]))
    assert len(spans) == 7
    rows = []
    fig, axes = plt.subplots(4, 2, figsize=(11, 9.5), layout='constrained', sharey=True)
    for axis, (subject, (start, baseline_end, onset, end)) in zip(axes.flat, spans):
        ecg = np.load(data / 'processed_ecg' / f'{subject}_ecg.npy', mmap_mode='r')
        assert 0 <= start < baseline_end <= onset < end <= len(ecg)
        for hop in hops:
            neighbors = profile_index(ecg[start:end], hop)
            cac, edge = corrected_arc_curve(neighbors, hop)
            index = np.argmin(cac[edge:-edge]) + edge
            times = (np.arange(len(cac)) * hop + M / 2) / FS
            truth = (onset - start) / FS
            predicted = times[index]
            midpoint = (end - start) / (2 * FS)
            span = times[edge:-edge]
            rows.append(dict(subject=subject, search_step_s=hop / FS,
                             span_s=(end - start) / FS, between_tasks_s=(onset - baseline_end) / FS,
                             actual_onset_s=truth, predicted_onset_s=predicted,
                             signed_error_s=predicted - truth, absolute_error_s=abs(predicted-truth),
                             within_30s=abs(predicted - truth) <= HIT_S, minimum_cac=cac[index],
                             midpoint_absolute_error_s=abs(midpoint-truth),
                             uniform_chance_within_30s=np.mean(abs(span-truth) <= HIT_S)))
            if hop == hops[0]:
                axis.plot(times / 60, cac, lw=.65, color='#172e4f', label='Corrected arc curve')
                axis.axvspan((baseline_end-start)/FS/60, truth/60, color='#888888', alpha=.13,
                             label='Between labeled tasks')
                axis.axvline(truth / 60, color='#a14629', ls='--', label='Annotated stress onset')
                axis.axvline(predicted / 60, color='#147e70', label='FLUSS boundary')
                axis.set(title=f'{subject}   |   error {predicted-truth:+.0f} s',
                         xlim=(0, (end-start)/FS/60), ylim=(0, 1.02))
            print(subject, hop / FS, f'{predicted-truth:+.2f} s', flush=True)
    axes.flat[-1].axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc='center', frameon=False)
    fig.suptitle('One FLUSS boundary per WESAD recording segment', weight='bold')
    fig.supxlabel('Minutes from baseline start')
    fig.supylabel('Corrected arc curve')
    fig.savefig(out / 'WESAD_FLUSS_Full_Span.png', dpi=170)
    plt.close(fig)
    results = pd.DataFrame(rows)
    results.to_csv(out / 'WESAD_FLUSS_Full_Span.csv', index=False, float_format='%.6f')
    print(results.groupby('search_step_s').agg(hits=('within_30s','sum'),
          median_error=('absolute_error_s','median'),
          median_midpoint_error=('midpoint_absolute_error_s','median'),
          expected_random_hits=('uniform_chance_within_30s','sum')).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[2] / 'data/WESAD')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--hops', type=int, nargs='+', default=[70, 35])
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    run(options.data, options.output, options.hops)
