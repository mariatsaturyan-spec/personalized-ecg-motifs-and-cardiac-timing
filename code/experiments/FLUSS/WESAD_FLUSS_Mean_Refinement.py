"""Refine offline FLUSS cuts using mean stress scores on both sides."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from WESAD_FLUSS_Hybrid import FS, STEP, EDGE, extract, confirm, subject_segments

RADIUS = 120 * FS
THRESHOLD = .5
MIN_SAME_HIGH_RISE = .15
METHODS = ['Median at FLUSS cut', 'Mean at FLUSS cut', 'Move cut: crossing',
           'Move cut: crossing or high rise']


def choose_nearby(cuts, permissible, pre, post, seeds):
    """For each seed, keep its closest qualifying point, then rank by score gain."""
    evidence = post-pre
    proposals = []
    for seed in seeds:
        distance = abs(cuts-seed)
        nearby = np.flatnonzero(permissible & (distance<=RADIUS))
        if len(nearby):
            first = nearby[np.lexsort((-post[nearby],-evidence[nearby],distance[nearby]))[0]]
            proposals.append((first,seed))
    if not proposals:
        return None,None
    return max(proposals,key=lambda p:(evidence[p[0]],post[p[0]],-abs(cuts[p[0]]-p[1])))


def evaluate(inputs):
    rows=[]
    for i,(info,_,_,cuts,windows,seeds) in enumerate(inputs):
        subject,start,prior_end,onset,end,amusement=info
        training=[p for j,p in enumerate(inputs) if j!=i]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000))
        model.fit(np.concatenate([p[1] for p in training]),np.concatenate([p[2] for p in training]))
        valid=np.isfinite(windows).all(axis=(1,2))
        probs=np.full(windows.shape[:2],np.nan)
        probs[valid]=model.predict_proba(windows[valid].reshape(-1,3))[:,1].reshape(-1,6)
        pre=probs[:,:3].mean(axis=1)
        post=probs[:,3:].mean(axis=1)
        delta=post-pre
        original=np.isin(cuts,list(seeds))
        regular=((cuts-EDGE)%STEP==0)
        crossing=(pre<THRESHOLD)&(post>=THRESHOLD)
        high_rise=(pre>=THRESHOLD)&(delta>=MIN_SAME_HIGH_RISE)
        median_gain,median_gate=confirm(probs)
        choices=[]
        for gain,accepted in [(median_gain,median_gate),(delta,crossing)]:
            passed=np.flatnonzero(original&accepted)
            j=int(passed[gain[passed].argmax()]) if len(passed) else None
            choices.append((j,cuts[j] if j is not None else None))
        choices.append(choose_nearby(cuts,(regular|original)&crossing,pre,post,seeds))
        choices.append(choose_nearby(cuts,(regular|original)&(crossing|high_rise),pre,post,seeds))
        truth=(onset-start)/FS
        control=(prior_end-start)/FS
        for name,(j,seed) in zip(METHODS,choices):
            cut=cuts[j]/FS if j is not None else np.nan
            error=cut-truth
            rows.append(dict(subject=subject,method=name,amusement_first=amusement,
                             control_end_s=control,onset_s=truth,span_s=(end-start)/FS,
                             seed_s=seed/FS if seed is not None else np.nan,
                             cut_s=cut,error_s=error,abs_error_s=abs(error),
                             hit_30s=abs(error)<=30,blocks_separated=control<=cut<=truth,
                             mean_before=pre[j] if j is not None else np.nan,
                             mean_after=post[j] if j is not None else np.nan,
                             acceptance=('both high' if high_rise[j] and not crossing[j] else 'crossing')
                             if j is not None else 'no cut'))
    return pd.DataFrame(rows)


def make_plot(d,out):
    fig,axes=plt.subplots(2,2,figsize=(11,8.8),sharex=True,sharey=True,layout='constrained')
    for ax,method in zip(axes.flat,METHODS):
        rows=d[d.method.eq(method)]
        y=np.arange(len(rows))
        ax.barh(y,(rows.onset_s-rows.control_end_s)/60,left=rows.control_end_s/60,
                height=.55,color='#e8ebef',label='Between labeled blocks')
        ax.scatter(rows.onset_s/60,y,c='#ad552f',marker='|',s=110,label='Annotated onset')
        ax.scatter(rows.cut_s/60,y,c='#14786a',marker='D',s=25,label='Selected cut')
        moved=rows.cut_s.ne(rows.seed_s)&rows.seed_s.notna()
        ax.scatter(rows.seed_s[moved]/60,y[moved],facecolors='none',edgecolors='#355c9c',s=23,label='FLUSS starting cut')
        for k,row in enumerate(rows.itertuples()):
            if pd.isna(row.cut_s):
                ax.text(2,k,'No cut',va='center',color='#617285',fontsize=8)
        ax.set(title=method,yticks=y,yticklabels=rows.subject,xlim=(0,70),ylim=(len(y)-.4,-.7))
    for ax in axes[-1]:
        ax.set_xlabel('Minutes from baseline start')
    h,l=axes[-1,-1].get_legend_handles_labels()
    fig.legend(h,l,ncol=4,loc='outside lower center',frameon=False)
    fig.suptitle('Refining FLUSS boundaries with mean stress scores',weight='bold')
    fig.savefig(out/'WESAD_FLUSS_Mean_Refinement.png',dpi=175,facecolor='white')
    plt.close(fig)


def main(data,out,workers):
    refs=pd.read_csv(data/'reference.csv').set_index('subject')
    source=pd.read_csv(data.parent/'complete_validation'/'computed_features.csv')
    training=source[source.Split.eq('calibration')][['Subject','Label','Start']]
    timeline=pd.read_csv(data/'condition_timeline.csv')
    spans=sorted(subject_segments(timeline),key=lambda x:int(x[0][1:]))
    assert len(spans)==15
    with ProcessPoolExecutor(max_workers=workers) as pool:
        inputs=list(pool.map(extract,[(data,s,int(refs.loc[s[0],'start_sample']),training) for s in spans]))
    d=evaluate(inputs)
    old=pd.read_csv(Path(__file__).parent/'WESAD_FLUSS_Hybrid_Results.csv')
    old=old[old.method.eq('FLUSS + stress confirmation')].set_index('subject')
    reproduced=d[d.method.eq(METHODS[0])].set_index('subject')
    np.testing.assert_allclose(reproduced.cut_s,old.loc[reproduced.index].cut_s,rtol=0,atol=1e-6,equal_nan=True)
    d.to_csv(out/'WESAD_FLUSS_Mean_Refinement.csv',index=False,float_format='%.6f')
    make_plot(d,out)
    print(d.groupby('method',sort=False).agg(cuts=('cut_s','count'),hits=('hit_30s','sum'),
          median_abs_error=('abs_error_s','median'),separated=('blocks_separated','sum')).to_string())
    print(d[d.subject.isin(['S10','S15'])].round(3).to_string(index=False))
    print('Common-cohort median errors:')
    print(d.pivot(index='subject',columns='method',values='abs_error_s').dropna().median().to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[2] / 'data/WESAD')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    main(args.data,args.output,args.workers)
