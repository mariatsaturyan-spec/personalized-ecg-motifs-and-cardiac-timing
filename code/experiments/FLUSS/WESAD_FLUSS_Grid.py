"""Compare full and local FLUSS scores for one offline WESAD boundary."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

import WESAD_FLUSS_Full_Span as fluss

FS = fluss.FS
HOP = 70
DT = HOP / FS
DURATIONS = (.75, 1.5, 3.)
CONTEXTS = ('Full', '5 min', '10 min')
SMOOTHING = (0, 15, 30)
MIN_SEGMENT = 60
GRID = ['snippet_s', 'context', 'smooth_s']


def subject_segments(timeline):
    for subject, phases in timeline.groupby('Subject', sort=False):
        tasks = phases.drop_duplicates('Condition').set_index('Condition')
        baseline, stress, amuse = (tasks.loc[name] for name in ('Baseline', 'Stress', 'Amusement'))
        with_amusement = baseline.End_Min <= amuse.Start_Min < stress.Start_Min
        last_control = amuse.End_Min if with_amusement else baseline.End_Min
        start, control, onset, end = np.rint(
            np.array([baseline.Start_Min, last_control, stress.Start_Min, stress.End_Min])
            * 60 * FS).astype(int)
        assert start < control < onset < end
        yield subject, start, control, onset, end, with_amusement


def arc_curve(ecg):
    return fluss.corrected_arc_curve(fluss.profile_index(ecg, HOP), HOP)[0]


def local_curve(ecg, size_s, n_profile):
    """Average overlapping local CACs with raised-cosine weights at their edges."""
    size = size_s * FS
    hop_block = size // (2 * HOP)
    last = (len(ecg) - size) // HOP
    starts = list(range(0, last + 1, hop_block))
    if starts[-1] != last:
        starts.append(last)
    total = np.zeros(n_profile)
    support = np.zeros(n_profile)
    for start in starts:
        local = arc_curve(ecg[start*HOP:start*HOP+size])
        weights = np.hanning(len(local))
        trim = round(fluss.EDGE_S / DT)
        weights[:trim] = 0
        weights[-trim:] = 0
        end = start+len(local)
        total[start:end] += local*weights
        support[start:end] += weights
    return np.divide(total, support, out=np.ones_like(total), where=support>0)


def result(subject, cohort, span, control, stress, prediction, desc):
    error = prediction-stress
    return dict(subject=subject, cohort=cohort, span_s=span, control_end_s=control,
                stress_onset_s=stress, cut_s=prediction, error_s=error,
                abs_error_s=abs(error), hit_30s=abs(error)<=30,
                blocks_separated=control<=prediction<=stress, **desc)


def score_subject(job):
    data, span_info = job
    subject, start, control, onset, end, with_amusement = span_info
    ecg = np.load(data/'processed_ecg'/f'{subject}_ecg.npy', mmap_mode='r')[start:end]
    assert len(ecg) == end-start
    span, control, stress = np.array([end-start, control-start, onset-start])/FS
    cohort = 'Amusement before stress' if with_amusement else 'Stress before amusement'
    rows = []
    for duration in DURATIONS:
        # Existing profile code uses the subsequence length when constructing the join.
        # Each worker runs its own process, so these lengths cannot affect another subject.
        fluss.M = round(duration*FS)
        full = arc_curve(ecg)
        times = np.arange(len(full))*DT+duration/2
        eligible = (times>=MIN_SEGMENT)&(times<=span-MIN_SEGMENT)
        for context in CONTEXTS:
            curve = full if context=='Full' else local_curve(ecg, int(context.split()[0])*60, len(full))
            for smoothing in SMOOTHING:
                filtered = uniform_filter1d(curve, round(smoothing/DT), mode='nearest') if smoothing else curve
                pred = times[eligible][filtered[eligible].argmin()]
                rows.append(result(subject, cohort, span, control, stress, pred,
                    dict(snippet_s=duration,context=context,smooth_s=smoothing,kind='Grid')))
    rows.append(result(subject, cohort, span, control, stress, .75*span,
                        dict(context='75% clock',kind='Control')))

    return rows


def summarize(grid, keys):
    return grid.groupby(keys,dropna=False).agg(
        median_abs_error_s=('abs_error_s','median'), mean_abs_error_s=('abs_error_s','mean'),
        median_signed_error_s=('error_s','median'), hits_30s=('hit_30s','sum'),
        blocks_separated=('blocks_separated','sum'), n=('subject','size')
    ).sort_values(['median_abs_error_s','hits_30s','mean_abs_error_s'],ascending=[True,False,True])


def choose_without_subject(grid):
    chosen = []
    for subject, group in grid.groupby('subject'):
        settings = summarize(grid[grid.subject.ne(subject)],GRID).index[0]
        row = group[np.logical_and.reduce([group[col].eq(value) for col,value in zip(GRID,settings)])]
        assert len(row)==1
        chosen.append(row.assign(kind='Leave-one-subject-out selection'))
    return pd.concat(chosen,ignore_index=True)


def figures(grid, summary, chosen, control, out):
    subjects = sorted(grid.subject.unique(),key=lambda s:int(s[1:]))
    fig, ax = plt.subplots(figsize=(11.5,9.5),layout='constrained')
    configs = list(product(DURATIONS,CONTEXTS,SMOOTHING))
    table = grid.pivot(index=GRID,columns='subject',values='error_s').reindex(configs)[subjects] / 60
    im=ax.imshow(table,aspect='auto',cmap='RdBu_r',vmin=-20,vmax=20)
    ax.set(xticks=range(len(subjects)),xticklabels=subjects,yticks=range(len(configs)),
           yticklabels=[f'{m:g} s   /   {c}   /   {sm:g} s' for m,c,sm in configs],
           xlabel='Participant',ylabel='Snippet length / context / CAC smoothing',
           title='Where each FLUSS setting placed the boundary')
    for i in range(len(configs)):
        for j in range(len(subjects)):
            val = table.iloc[i,j]
            ax.text(j,i,f'{val:+.1f}',ha='center',va='center',fontsize=6.6,
                    color='white' if abs(val)>13 else '#172c44')
    for i in (8.5,17.5):
        ax.axhline(i,color='black',lw=.7)
    fig.colorbar(im,ax=ax,label='Minutes relative to annotated stress onset',extend='both')
    fig.savefig(out/'WESAD_FLUSS_Grid_Boundaries.png',dpi=200,facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(2,2,figsize=(13,10),layout='constrained',sharex=True,sharey=True)
    views=[]
    for context in CONTEXTS:
        best=summary.reset_index().query('context == @context').iloc[0]
        subset=grid[(grid.context==context)&(grid.snippet_s==best.snippet_s)&(grid.smooth_s==best.smooth_s)]
        label=f'{context} • {best.snippet_s:g} s snippets, {best.smooth_s:g} s smoothing'
        views.append((subset,label))
    views.append((chosen,'Settings selected on the other 14 participants'))
    for ax,(view,title) in zip(axes.flat,views):
        d=view.set_index('subject').loc[subjects]
        t=control.set_index('subject').loc[subjects]
        y=np.arange(len(d))
        ax.barh(y,(d.stress_onset_s-d.control_end_s)/60,left=d.control_end_s/60,
                height=.58,color='#e8ebef',label='Between labeled blocks')
        ax.scatter(d.stress_onset_s/60,y,color='#aa492e',marker='|',s=130,label='Annotated onset')
        ax.scatter(d.cut_s/60,y,color='#14776b',marker='D',s=25,label='FLUSS cut')
        ax.scatter(t.cut_s/60,y,facecolor='none',edgecolor='#3159a0',marker='o',s=25,label='75% clock cut')
        ax.set(title=title,yticks=y,yticklabels=subjects,xlim=(0,70),ylim=(len(d)-.4,-.7))
        ax.grid(axis='x',alpha=.18)
        for side in ('top','right'):
            ax.spines[side].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel('Minutes from baseline start')
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
    fig.suptitle('Predicted FLUSS cuts and annotated stress onset',fontsize=17,weight='bold')
    fig.savefig(out/'WESAD_FLUSS_Grid_Timelines.png',dpi=180,facecolor='white')
    plt.close(fig)


def main(data, out, workers):
    timeline = pd.read_csv(data/'condition_timeline.csv')
    segments = list(subject_segments(timeline))
    assert len(segments)==15 and sum(s[-1] for s in segments)==8
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[row for result_rows in pool.map(score_subject,[(data,s) for s in segments]) for row in result_rows]
    results=pd.DataFrame(rows)
    grid=results[results.kind.eq('Grid')]
    control=results[results.kind.eq('Control')]
    assert len(grid)==405 and grid.groupby(GRID).subject.nunique().eq(15).all()
    for name,group in grid.groupby('cohort'):
        old=pd.read_csv(Path(__file__).parent / ('WESAD_FLUSS_Amusement.csv' if name.startswith('Amusement') else 'WESAD_FLUSS_Full_Span.csv'))
        if name.startswith('Amusement'):
            expected=old.set_index('subject').one_pred_stress_s.copy()
            expected.loc['S15']=2898.85
        else:
            expected=old[old.search_step_s.eq(.1)].set_index('subject').predicted_onset_s
        reference=group[(group.snippet_s==1.5)&(group.context=='Full')&(group.smooth_s==0)].set_index('subject').cut_s
        np.testing.assert_allclose(reference,expected.loc[reference.index],rtol=0,atol=1e-6)
    summary=summarize(grid,GRID)
    chosen=choose_without_subject(grid)
    pd.concat([results,chosen]).to_csv(out/'WESAD_FLUSS_Grid_Predictions.csv',index=False,float_format='%.6f')
    summary.to_csv(out/'WESAD_FLUSS_Grid_Summary.csv',float_format='%.6f')
    figures(grid,summary,chosen,control,out)
    print(summary.head(12).to_string())
    print(summarize(pd.concat([chosen,control]),['kind']).to_string())
    print(summarize(pd.concat([chosen,control]),['cohort','kind']).to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[2] / 'data/WESAD')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    main(args.data,args.output,args.workers)
