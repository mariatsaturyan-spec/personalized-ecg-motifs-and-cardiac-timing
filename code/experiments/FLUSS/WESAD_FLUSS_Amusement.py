"""One- and two-boundary FLUSS on continuous baseline-amusement-stress ECG."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from WESAD_FLUSS_Full_Span import FS, M, HIT_S, profile_index, corrected_arc_curve

PHASES = ('Baseline', 'Amusement', 'Stress')
HOP = 70


def eligible_spans(timeline):
    for subject, phases in timeline.groupby('Subject'):
        tasks = phases[phases.Condition.isin(PHASES)].sort_values('Start_Min')
        if tuple(tasks.Condition) == PHASES:
            samples = tasks[['Start_Min', 'End_Min']].to_numpy() * (60 * FS)
            yield subject, np.rint(samples).astype(int)


def find_boundaries(cac, edge):
    """Pick the global minimum, then the next outside its exclusion zone."""
    scores = cac.copy()
    scores[:edge] = np.inf
    scores[-edge:] = np.inf
    first = int(scores.argmin())
    scores[max(0, first-edge):first+edge+1] = np.inf
    second = int(scores.argmin())
    assert np.isfinite(scores[second]) and abs(first-second) > edge
    return first, np.sort([first, second])


def labeled_recall(tasks, end, boundaries, classes):
    edges = np.r_[0, boundaries, end]
    recall = []
    for (start, stop), cls in zip(tasks, classes):
        overlap = max(0.0, min(stop, edges[cls+1]) - max(start, edges[cls]))
        recall.append(overlap / (stop-start))
    return np.array(recall)


def gap_hit(predicted, previous_end, onset):
    return bool(previous_end <= predicted <= onset)


def run(data, output):
    timeline = pd.read_csv(data / 'condition_timeline.csv')
    spans = sorted(eligible_spans(timeline), key=lambda pair: int(pair[0][1:]))
    assert len(spans) == 8
    rows = []
    fig, axes = plt.subplots(4, 2, figsize=(11, 9.5), sharey=True, layout='constrained')
    for axis, (subject, samples) in zip(axes.flat, spans):
        start, end = samples[0, 0], samples[-1, 1]
        ecg = np.load(data / 'processed_ecg' / f'{subject}_ecg.npy', mmap_mode='r')
        assert 0 <= start < end <= len(ecg) and np.all(np.diff(samples.ravel()) > 0)
        cac, edge = corrected_arc_curve(profile_index(ecg[start:end], HOP), HOP)
        first, pair = find_boundaries(cac, edge)
        seconds = (np.arange(len(cac)) * HOP + M / 2) / FS
        tasks = (samples - start) / FS
        end_s = (end-start) / FS
        amusement, stress = tasks[1:, 0]
        p, (a, b) = seconds[first], seconds[pair]
        r1 = labeled_recall(tasks, end_s, [p], [0, 0, 1])
        r2 = labeled_recall(tasks, end_s, [a, b], [0, 1, 2])
        nonstress = np.average(r1[:2], weights=np.diff(tasks[:2], axis=1).ravel())
        row = dict(subject=subject, span_s=end_s, search_step_s=HOP/FS,
                   baseline_end_s=tasks[0,1], amusement_onset_s=amusement,
                   amusement_end_s=tasks[1,1], stress_onset_s=stress,
                   one_pred_stress_s=p, one_stress_error_s=p-stress,
                   one_stress_hit_30s=abs(p-stress)<=HIT_S,
                   one_stress_gap_hit=gap_hit(p,tasks[1,1],stress),
                   two_pred_amusement_s=a,two_pred_stress_s=b,
                   two_amusement_error_s=a-amusement,two_stress_error_s=b-stress,
                   two_amusement_hit_30s=abs(a-amusement)<=HIT_S,
                   two_stress_hit_30s=abs(b-stress)<=HIT_S,
                   two_both_hit_30s=abs(a-amusement)<=HIT_S and abs(b-stress)<=HIT_S,
                   two_amusement_gap_hit=gap_hit(a,tasks[0,1],amusement),
                   two_stress_gap_hit=gap_hit(b,tasks[1,1],stress),
                   one_baseline_recall=r1[0],one_amusement_recall=r1[1],one_stress_recall=r1[2],
                   one_balanced_accuracy=(nonstress+r1[2])/2,
                   two_baseline_recall=r2[0],two_amusement_recall=r2[1],two_stress_recall=r2[2],
                   two_balanced_accuracy=r2.mean())
        rows.append(row)
        for i in (0, 1):
            axis.axvspan(tasks[i, 1]/60, tasks[i+1,0]/60, color='#e7e9ed', lw=0)
        axis.plot(seconds/60, cac, color='#263c57', lw=.75)
        for pos in (amusement, stress):
            axis.axvline(pos/60, ls='--', color='#a94623', lw=1.1)
        # The one-boundary prediction is also one of the two-boundary predictions.
        axis.vlines(p/60, 0, .33, color='#2461a3', lw=2.2)
        axis.vlines(np.array([a,b])/60, .35, 1, color='#198475', lw=1.4)
        axis.set(xlim=(0,end_s/60),ylim=(0,1.02),title=subject)
        print(subject, f'one {p-stress:+.1f} s, two {a-amusement:+.1f}/{b-stress:+.1f} s', flush=True)
    fig.suptitle('FLUSS on WESAD recordings with amusement before stress', weight='bold')
    for axis in axes[-1]:
        axis.set_xlabel('Minutes from baseline start')
    fig.supylabel('Corrected arc curve')
    fig.legend(handles=[
        Line2D([], [], color='#a94623', ls='--', label='Annotated task starts'),
        Line2D([], [], color='#2461a3', lw=2.2, label='One predicted boundary'),
        Line2D([], [], color='#198475', label='Two predicted boundaries'),
        Patch(facecolor='#e7e9ed', label='Between labeled tasks')],
        ncol=2, loc='outside lower center', frameon=False)
    fig.savefig(output / 'WESAD_FLUSS_Amusement.png', dpi=170)
    plt.close(fig)
    results = pd.DataFrame(rows)
    results.to_csv(output / 'WESAD_FLUSS_Amusement.csv', index=False, float_format='%.6f')
    print(results.filter(regex='hit').sum())
    print(results.filter(regex='recall|accuracy').mean())
    print(results.filter(regex='error').abs().median())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[2] / 'data/WESAD')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.data, args.output)
