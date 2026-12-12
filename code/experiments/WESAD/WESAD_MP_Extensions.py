"""Compute three exploratory Matrix Profile extensions on the existing WESAD split."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FS = 700
LENGTH = 1050
STRIDE = 70
SCALES = (1., .90, .95, 1.05, 1.10)
KEY = ['Subject', 'Split', 'Label', 'Start', 'End']


def snippet_matrix(signal, starts, length=LENGTH):
    snippets = np.lib.stride_tricks.sliding_window_view(signal, length)[starts]
    if length != LENGTH:
        indices = np.linspace(0, length - 1, LENGTH)
        left = indices.astype(int)
        weight = indices - left
        snippets = snippets[:, left] * (1 - weight) + snippets[:, np.minimum(left + 1, length - 1)] * weight
    snippets = snippets.astype(np.float32)
    snippets -= snippets.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(snippets, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    return snippets[valid] / norms[valid], starts[valid]


def profile(query, signal):
    """MASS-style z-normalized Euclidean distance divided by sqrt(query length)."""
    signal = np.asarray(signal, dtype=np.float64)
    signal = signal - signal.mean()
    q = np.asarray(query, dtype=np.float64)
    q = q - q.mean()
    m = len(q)
    s = np.r_[0., np.cumsum(signal)]
    ss = np.r_[0., np.cumsum(signal ** 2)]
    centered_energy = ss[m:] - ss[:-m] - (s[m:] - s[:-m]) ** 2 / m
    dots = fftconvolve(signal, q[::-1], mode='valid')
    good = centered_energy > 1e-12
    corr = np.divide(dots, np.sqrt(np.maximum(centered_energy, 0)) * np.linalg.norm(q),
                     where=good, out=np.zeros_like(dots))
    distance = np.sqrt(2 * (1 - np.clip(corr, -1, 1)))
    distance[~good] = np.inf
    return distance


def squared_distance(left, right):
    return 2 * (1 - np.clip(left @ right.T, -1, 1))


def discover_shapelets(signal, discovery):
    templates, records = [], []
    groups = []
    for label in (0, 1):
        rows = discovery[discovery.Label.eq(label)]
        first, last = rows.Start.min(), rows.End.max()
        groups.append(snippet_matrix(signal, np.arange(first, last - LENGTH + 1, STRIDE)))
    for label, (queries, starts) in enumerate(groups):
        reference, _ = groups[1 - label]
        same = squared_distance(queries, queries)
        same[np.abs(starts[:, None] - starts) < LENGTH] = np.inf
        own = np.sqrt(same.min(axis=1))
        other = np.sqrt(squared_distance(queries, reference).min(axis=1))
        idx = int(np.argmax(other - own))
        start = int(starts[idx])
        templates.append(signal[start:start + LENGTH])
        records.append((label, start / FS, float(own[idx]), float(other[idx])))
    return templates, records


def discover_scaled_pair(signal):
    starts = np.arange(0, len(signal) - LENGTH + 1, STRIDE)
    queries, starts = snippet_matrix(signal, starts)
    best = None
    for scale in SCALES:
        length = round(LENGTH * scale)
        bank, positions = snippet_matrix(signal, np.arange(0, len(signal) - length + 1, STRIDE), length)
        distances = squared_distance(queries, bank)
        delta = positions[None, :] - starts[:, None]
        distances[(delta < LENGTH) & (delta > -length)] = np.inf
        i, j = np.unravel_index(distances.argmin(), distances.shape)
        score = float(np.sqrt(distances[i, j]))
        item = (scale, starts[i] / FS, positions[j] / FS, score)
        if scale == 1:
            fixed = item
        if best is None or score < best[-1]:
            best = item
    return fixed, best


def discord(window):
    queries, starts = snippet_matrix(window, np.arange(0, len(window) - LENGTH + 1, STRIDE))
    distances = squared_distance(queries, queries)
    distances[np.abs(starts[:, None] - starts) < LENGTH] = np.inf
    nearest = distances.min(axis=1)
    idx = int(np.argmax(nearest))
    return float(np.sqrt(nearest[idx])), starts[idx] / FS


def scaled_templates(motifs):
    positions = np.linspace(0, 1, LENGTH)
    return [(scale, [np.interp(np.linspace(0, 1, round(LENGTH * scale)), positions, m)
                     for m in motifs]) for scale in SCALES]


def score_window(window, shapes, scaled):
    shape_baseline, shape_stress = [float(profile(q, window).min()) for q in shapes]
    # Use the same starting positions across all scale factors and the 1x control.
    count = len(window) - max(len(queries[0]) for _, queries in scaled) + 1
    curves = np.array([np.minimum.reduce([profile(q, window)[:count] for q in queries])
                       for _, queries in scaled])
    fixed = curves[0]
    better = curves.min(axis=0)
    peak, offset = discord(window)
    return (shape_baseline, shape_stress, shape_baseline - shape_stress, peak, offset,
            fixed.mean(), better.mean(), (fixed - better).mean())


def run(root, out):
    data = root / 'data'
    rows = pd.read_csv(root / 'complete_validation' / 'computed_features.csv')
    refs = pd.read_csv(data / 'reference.csv').set_index('subject')
    frames, shapes, pairs = [], [], []
    features = ['shape_baseline', 'shape_stress', 'shapelet_margin', 'discord_max',
                'discord_offset_s', 'fixed_scale_distance', 'scaled_distance', 'scale_gain']
    for subject, group in rows.groupby('Subject'):
        group = group.sort_values('Start').copy()
        cal = group.Split.eq('calibration')
        assert group[cal].Label.value_counts().to_dict() == {0: 16, 1: 16}
        order = group.groupby(['Split', 'Label']).cumcount()
        discovery = cal & (order < 5)
        fit = cal & (order >= 7)
        for label in (0, 1):
            assert group.loc[discovery & group.Label.eq(label), 'End'].max() <= group.loc[fit & group.Label.eq(label), 'Start'].min()
        group['Role'] = np.select([discovery, fit, cal], ['discovery', 'fit', 'gap'], default='test')
        ecg = np.load(data / 'processed_ecg' / f'{subject}_ecg.npy', mmap_mode='r')
        templates, records = discover_shapelets(ecg, group[discovery])
        shapes.extend((subject, *r) for r in records)
        ref = refs.loc[subject]
        fixed, best = discover_scaled_pair(ecg[ref.start_sample:ref.end_sample])
        pairs.extend((subject, rule, *r) for rule, r in [('fixed', fixed), ('scale_search', best)])
        with np.load(data / 'zhanna_comparisons' / 'v3_fair_30second' / f'{subject}_motifs.npz') as bank:
            scaled = scaled_templates(bank['motifs'])
        group[features] = [score_window(ecg[r.Start:r.End], templates, scaled)
                           for r in group.itertuples()]
        frames.append(group[KEY + ['Role', 'local_near', 'Delta_HR', 'Delta_logRMSSD'] + features])
        print(subject, flush=True)
    all_rows = pd.concat(frames, ignore_index=True)
    assert all_rows[all_rows.Role.eq('test')].Label.value_counts().to_dict() == {0: 341, 1: 236}
    assert np.isfinite(all_rows[features].to_numpy()).all()
    assert (all_rows.scale_gain >= -1e-12).all()
    all_rows.to_csv(out / 'windows.csv', index=False)
    pd.DataFrame(shapes, columns=['Subject', 'Shapelet_class', 'Start_s', 'Within_class', 'Other_class']).to_csv(out / 'shapelets.csv', index=False)
    pd.DataFrame(pairs, columns=['Subject', 'Search', 'Scale', 'Anchor_in_reference_s', 'Match_in_reference_s', 'Distance']).to_csv(out / 'pairs.csv', index=False)
    calculate_metrics(all_rows, out)


def calculate_metrics(rows, out):
    control = ['local_near', 'Delta_HR', 'Delta_logRMSSD']
    configurations = {
        'MP + HRV control': control,
        'Shapelet': ['shapelet_margin'],
        'Discord': ['discord_max'],
        'Fixed-scale distance': ['fixed_scale_distance'],
        'Scaled distance': ['scaled_distance'],
        '+ shapelet': control + ['shapelet_margin'],
        '+ discord': control + ['discord_max'],
        '+ time scaling': control + ['scale_gain'],
        '+ all three': control + ['shapelet_margin', 'discord_max', 'scale_gain'],
    }
    metrics, predictions = [], []
    for subject, group in rows.groupby('Subject'):
        fit, test = group[group.Role.eq('fit')], group[group.Role.eq('test')]
        y = test.Label
        for name, cols in configurations.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
            model.fit(fit[cols], fit.Label)
            pr = model.predict_proba(test[cols])[:, 1]
            pred = pr >= .5
            metrics.append((subject, name, f1_score(y, pred, zero_division=0), roc_auc_score(y, pr),
                            balanced_accuracy_score(y, pred), matthews_corrcoef(y, pred)))
            predictions.append(test[KEY].assign(Model=name, Stress_probability=pr, Prediction=pred.astype(int)))
    by_person = pd.DataFrame(metrics, columns=['Subject', 'Model', 'F1', 'AUROC', 'Balanced_accuracy', 'MCC'])
    by_person.to_csv(out / 'participant_metrics.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / 'predictions.csv', index=False)
    summary = by_person.groupby('Model', sort=False)[['F1', 'AUROC', 'Balanced_accuracy', 'MCC']].mean()
    pivot = by_person.pivot(index='Subject', columns='Model', values='F1')
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(pivot), size=(10000, len(pivot)))
    for name in configurations:
        delta = (pivot[name] - pivot['MP + HRV control']).to_numpy()
        summary.loc[name, ['Delta_F1', 'F1_CI_low', 'F1_CI_high']] = [
            delta.mean(), *np.quantile(delta[idx].mean(axis=1), [.025, .975])]
    summary.to_csv(out / 'WESAD_MP_Extension_Results.csv')
    print(summary.round(4).to_string())


if __name__ == '__main__':
    output = Path(__file__).resolve().parent
    run(output.parent, output)
