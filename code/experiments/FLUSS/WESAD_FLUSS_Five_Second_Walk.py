"""Move the deepest FLUSS cut right while adjacent ECG scores are increasing."""
import argparse
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from WESAD_FLUSS_Hybrid import FS, WINDOW, profiles, subject_segments

STEP = 5 * FS


def participant_features(data, subject, reference, rows):
    ecg = np.load(data/'processed_ecg'/f'{subject}_ecg.npy',mmap_mode='r')
    peaks = np.load(data/'rpeaks'/f'{subject}_peaks.npy')
    with np.load(data/'zhanna_comparisons/v3_fair_30second'/f'{subject}_motifs.npz') as saved:
        motifs = saved['motifs']

    @lru_cache(maxsize=None)
    def raw(left):
        right = left+WINDOW
        points = peaks[np.searchsorted(peaks,left):np.searchsorted(peaks,right)]
        rr = np.diff(points)/FS
        rmssd = np.sqrt(np.mean(np.diff(rr)**2)) if len(rr)>=4 else 0
        if rmssd<=0:
            return np.full(3,np.nan)
        distance = np.minimum.reduce(list(profiles(ecg[left:right],motifs))).mean()
        return np.array([distance,60/rr.mean(),np.log(rmssd)])

    baseline = np.stack([raw(i) for i in range(reference,reference+10*WINDOW,WINDOW)])
    center = np.median(baseline,axis=0)
    scale = np.maximum(1e-6,1.4826*np.median(abs(baseline-center),axis=0))
    train = (np.stack([raw(int(i)) for i in rows.Start])-center)/scale
    assert len(train)==32 and np.isfinite(train).all()

    def features(left):
        return (raw(left)-center)/scale

    return train,rows.Label.to_numpy(),features


def walk(seed, limit, get_score):
    history=[]
    last_positive = None
    for cut in range(seed,limit+1,STEP):
        a,b=get_score(cut-WINDOW),get_score(cut)
        history.append((cut,a,b))
        if not np.isfinite([a,b]).all():
            return None,last_positive,'missing score',history
        if b<=a:
            return cut,last_positive,'right score equal or lower',history
        last_positive=cut
    return None,last_positive,'end of recording',history


def plot(rows,trace,out):
    fig,(ax,zoom)=plt.subplots(1,2,figsize=(12,6.5),layout='constrained')
    y=np.arange(len(rows))
    ax.barh(y,(rows.annotated_onset_s-rows.previous_task_end_s)/60,
            left=rows.previous_task_end_s/60,height=.55,color='#e8ebef',label='Between labeled tasks')
    ax.scatter(rows.annotated_onset_s/60,y,c='#ad552f',marker='|',s=100,label='Annotated stress start')
    ax.scatter(rows.fluss_cut_s/60,y,marker='o',facecolor='none',edgecolor='#355c9c',s=40,label='Initial FLUSS cut')
    ax.scatter(rows.stop_cut_s/60,y,marker='D',c='#14786a',s=17,label='Final cut')
    ax.set(yticks=y,yticklabels=rows.subject,ylim=(len(y)-.4,-.7),xlim=(0,70),
           xlabel='Minutes from baseline start',title='All 15 participants')
    ax.legend(loc='upper left',fontsize=8,frameon=False)
    example=trace[trace.subject.eq('S15')]
    t=example.cut_s-example.cut_s.iloc[0]
    zoom.plot(t,example.left_score,'o-',color='#355c9c',label='30 s before the cut')
    zoom.plot(t,example.right_score,'D-',color='#14786a',label='30 s after the cut')
    zoom.set(xlabel='Seconds moved from the initial FLUSS cut',ylabel='Stress score',
             ylim=(0,1),title='S15 · scores at each step')
    zoom.legend(loc='upper left',fontsize=9,frameon=False)
    for a in (ax,zoom):
        a.grid(alpha=.16)
        for side in ('top','right'):
            a.spines[side].set_visible(False)
    fig.suptitle('Five-second search around the FLUSS cut',fontsize=17,weight='bold')
    fig.savefig(out/'WESAD_FLUSS_Five_Second_Walk.png',dpi=175,facecolor='white')
    plt.close(fig)


def main(data,out):
    root=Path(__file__).resolve().parent
    refs=pd.read_csv(data/'reference.csv').set_index('subject')
    windows=pd.read_csv(data.parent/'complete_validation'/'computed_features.csv')
    labels=windows[windows.Split.eq('calibration')]
    timeline=pd.read_csv(data/'condition_timeline.csv')
    prior=pd.read_csv(root/'WESAD_FLUSS_Hybrid_Results.csv').query("method=='FLUSS only'").set_index('subject')
    original_candidates=pd.read_csv(root/'WESAD_FLUSS_Hybrid_Candidates.csv')
    spans=sorted(subject_segments(timeline),key=lambda s:int(s[0][1:]))
    inputs={s:participant_features(data,s,int(refs.loc[s,'start_sample']),labels[labels.Subject.eq(s)])
            for s,*_ in spans}
    rows,step_rows=[],[]
    for subject,start,control,onset,end,_ in spans:
        training=[item for s,item in inputs.items() if s!=subject]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000))
        model.fit(np.concatenate([p[0] for p in training]),np.concatenate([p[1] for p in training]))
        features=inputs[subject][2]

        @lru_cache(maxsize=None)
        def score(relative_start):
            x=features(start+relative_start)
            return model.predict_proba(x[None])[0,1] if np.isfinite(x).all() else np.nan

        seed=round(prior.loc[subject,'cut_s']*FS)
        old=original_candidates[original_candidates.subject.eq(subject)]
        old=old.loc[np.isclose(old.cut_s,seed/FS,rtol=0,atol=1e-6)].iloc[0]
        np.testing.assert_allclose(
            [np.median([score(seed+k*WINDOW) for k in range(-3,0)]),
             np.median([score(seed+k*WINDOW) for k in range(3)])],
            [old.prob_before,old.prob_after],atol=1e-6,rtol=0)
        stop,last_positive,reason,steps=walk(seed,end-start-WINDOW,score)
        truth=(onset-start)/FS
        initial=seed/FS
        final=stop/FS if stop is not None else np.nan
        last=last_positive/FS if last_positive is not None else np.nan
        rows.append(dict(subject=subject,fluss_cut_s=initial,stop_cut_s=final,last_positive_cut_s=last,
                         annotated_onset_s=truth,previous_task_end_s=(control-start)/FS,
                         initial_error_s=initial-truth,final_error_s=final-truth,
                         moved_s=final-initial,initial_left_score=steps[0][1],initial_right_score=steps[0][2],
                         final_left_score=steps[-1][1],final_right_score=steps[-1][2],stop_reason=reason))
        step_rows.extend(dict(subject=subject,step=k,cut_s=t/FS,left_score=a,right_score=b)
                         for k,(t,a,b) in enumerate(steps))
    d=pd.DataFrame(rows)
    trace=pd.DataFrame(step_rows)
    assert len(d)==15
    d.to_csv(out/'WESAD_FLUSS_Five_Second_Walk.csv',index=False,float_format='%.6f')
    trace.to_csv(out/'WESAD_FLUSS_Five_Second_Steps.csv',index=False,float_format='%.6f')
    plot(d,trace,out)
    print(d.round(4).to_string(index=False))
    for name in ['initial_error_s','final_error_s']:
        err=d[name].abs()
        print(name, 'median',err.median(),'hits',err.le(30).sum())
    delta=d.final_error_s.abs()-d.initial_error_s.abs()
    print('improved',sum(delta<-1e-7),'same',sum(abs(delta)<=1e-7),'worse',sum(delta>1e-7))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[2] / 'data/WESAD')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    main(args.data,args.output)
