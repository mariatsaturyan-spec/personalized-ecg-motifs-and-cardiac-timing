"""Offline comparison of two-sided and forward-only Matrix Profile arcs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from WESAD_FLUSS_Full_Span import FS, M, corrected_arc_curve
from WESAD_FLUSS_Grid import subject_segments

HOP = 70
EDGE_SECONDS = 90
METHODS = ('Two-sided original', 'Two-sided matched correction', 'Forward-only')


def nearest_indices(signal, m=M, hop=HOP):
    """Evaluate each nontrivial pair once and retain both nearest-neighbor profiles."""
    if not np.isfinite(signal).all():
        raise ValueError('Nonfinite ECG samples')
    snippets = np.array(np.lib.stride_tricks.sliding_window_view(signal,m)[::hop],
                        dtype=np.float32,order='C',copy=True)
    snippets -= snippets.mean(axis=1,keepdims=True)
    norm = np.linalg.norm(snippets,axis=1,keepdims=True)
    if np.any(norm==0):
        raise ValueError('Constant ECG subsequence')
    snippets /= norm
    n = len(snippets)
    e = ((m+3)//4)//hop
    both,forward = np.full(n,-1),np.full(n,-1)
    best = np.full(n,-np.inf,dtype=np.float32)
    block=512
    for a in range(0,n,block):
        b=min(a+block,n)
        corr = snippets[a:b] @ snippets[a:].T
        ix=np.arange(b-a)
        for i in ix:
            corr[i,:i+e+1]=-np.inf
        j=corr.argmax(axis=1)
        values=corr[ix,j]
        valid=np.isfinite(values)
        forward[a:b][valid]=a+j[valid]
        improves=values>best[a:b]
        best[a:b][improves]=values[improves]
        both[a:b][improves]=a+j[improves]
        cols=np.arange(n-a)
        j=corr.argmax(axis=0)
        values=corr[j,cols]
        improves=values>best[a:]
        best[a:][improves]=values[improves]
        both[a:][improves]=a+j[improves]
    assert np.all(both>=0)
    assert np.array_equal(forward>=0,np.arange(n)<n-e-1)
    return both,forward,e


def crossing_counts(neighbors):
    valid=neighbors>=0
    origin=np.flatnonzero(valid)
    other=neighbors[valid]
    n=len(neighbors)
    return (np.bincount(np.minimum(origin,other),minlength=n)
            - np.bincount(np.maximum(origin,other),minlength=n)).cumsum()


def expected_forward_crossings(n,e,denominator):
    """Expected crossings under uniform choice from each origin's allowed matches."""
    k=np.arange(n)
    valid=n-e-1
    inv=1/denominator[:valid]
    weighted=np.r_[0.,np.cumsum(inv)]
    start=np.r_[0.,np.cumsum(inv*(n-1-e-np.arange(valid)))]
    far=np.clip(k-e+1,0,valid)
    near=np.minimum(k+1,valid)
    return (n-1-k)*weighted[far]+start[near]-start[far]


def direction_corrected(neighbors,e,forward_only):
    i=np.arange(len(neighbors))
    right=np.maximum(0,len(i)-i-1-e)
    left=np.maximum(0,i-e)
    denominator=right if forward_only else right+left
    ideal=expected_forward_crossings(len(i),e,denominator)
    if not forward_only:
        # Reversal maps the cut after index k to the cut after n-2-k.
        ideal += np.r_[ideal[-2::-1],0.]
    return np.minimum(1,np.divide(crossing_counts(neighbors),ideal,
                                   out=np.ones(len(i)),where=ideal>1e-9))


def evaluate(job):
    data,(subject,start,control,onset,end,amusement)=job
    ecg=np.load(data/'processed_ecg'/f'{subject}_ecg.npy',mmap_mode='r')[start:end]
    assert len(ecg)==end-start
    both,forward,e=nearest_indices(ecg)
    curve_original,_=corrected_arc_curve(both,HOP)
    curves=(curve_original,direction_corrected(both,e,False),direction_corrected(forward,e,True))
    ts=(np.arange(len(both))*HOP+M/2)/FS
    duration=(end-start)/FS
    truth=(onset-start)/FS
    prev=(control-start)/FS
    eligible=(ts>=EDGE_SECONDS)&(ts<=duration-EDGE_SECONDS)
    rows=[]
    for name,curve in zip(METHODS,curves):
        ix=np.flatnonzero(eligible)[curve[eligible].argmin()]
        cut=ts[ix]
        rows.append(dict(subject=subject,amusement_first=amusement,method=name,cut_s=cut,
                         annotated_onset_s=truth,last_control_end_s=prev,span_s=duration,
                         error_s=cut-truth,abs_error_s=abs(cut-truth),
                         hit_30s=abs(cut-truth)<=30,blocks_separated=prev<=cut<=truth,
                         minimum_cac=curve[ix]))

    return rows,(ts,curves)


def figure(d,curves,out):
    fig,(ax,example)=plt.subplots(1,2,figsize=(12,6.3),layout='constrained')
    regular=d[d.method.eq(METHODS[1])]
    forward=d[d.method.eq(METHODS[2])]
    y=np.arange(len(regular))
    ax.barh(y,(regular.annotated_onset_s-regular.last_control_end_s)/60,
            left=regular.last_control_end_s/60,height=.55,color='#e8ebef',label='Between labeled tasks')
    ax.scatter(regular.annotated_onset_s/60,y,c='#a5482b',marker='|',s=125,label='Annotated stress onset')
    ax.scatter(regular.cut_s/60,y,marker='o',s=37,facecolors='none',edgecolors='#315894',label='Two-sided cut')
    ax.scatter(forward.cut_s/60,y,marker='D',s=24,c='#147769',label='Forward-only cut')
    ax.set(title='All 15 participants',xlabel='Minutes from baseline start',
           yticks=y,yticklabels=regular.subject,xlim=(0,70),ylim=(len(y)-.4,-.7))
    ax.legend(loc='upper left',fontsize=8,frameon=False)
    # Select the example with the largest shift in cut time, independent of onset labels.
    j=int(np.argmax(abs(regular.cut_s.to_numpy()-forward.cut_s.to_numpy())))
    r,f=regular.iloc[j],forward.iloc[j]
    times,profile=curves[j]
    example.plot(times/60,profile[1],c='#315894',lw=.9,label='Two-sided curve')
    example.plot(times/60,profile[2],c='#147769',lw=.9,label='Forward-only curve')
    example.axvline(r.cut_s/60,c='#315894',ls=':',lw=1.5)
    example.axvline(f.cut_s/60,c='#147769',ls=':',lw=1.5)
    example.axvline(r.annotated_onset_s/60,c='#a5482b',ls='--',label='Annotated stress onset')
    example.set(title=f'{r.subject} · largest difference between cuts',xlabel='Minutes from baseline start',
                ylabel='Corrected arc curve',xlim=(0,r.span_s/60),ylim=(0,1.03))
    example.legend(loc='best',fontsize=8,frameon=False)
    for axis in (ax,example):
        axis.grid(alpha=.16)
        axis.spines[['top','right']].set_visible(False)
    fig.suptitle('Does matching direction change the FLUSS boundary?',weight='bold',fontsize=17)
    fig.savefig(out/'WESAD_FLUSS_Match_Direction.png',dpi=175,facecolor='white')
    plt.close(fig)


def main(data,out,workers):
    timeline=pd.read_csv(data/'condition_timeline.csv')
    spans=sorted(subject_segments(timeline),key=lambda row:int(row[0][1:]))
    assert len(spans)==15
    with ProcessPoolExecutor(max_workers=workers) as pool:
        collected=list(pool.map(evaluate,[(data,r) for r in spans]))
    d=pd.DataFrame([r for rows,_ in collected for r in rows])
    previous=pd.read_csv(Path(__file__).parent/'WESAD_FLUSS_Hybrid_Results.csv')
    previous=previous[previous.method.eq('FLUSS only')].set_index('subject')
    actual=d[d.method.eq(METHODS[0])].set_index('subject')
    np.testing.assert_allclose(actual.cut_s,previous.loc[actual.index].cut_s,atol=1e-6,rtol=0)
    d.to_csv(out/'WESAD_FLUSS_Match_Direction.csv',index=False,float_format='%.8f')
    figure(d,[curve for _,curve in collected],out)
    print(d.groupby('method',sort=False).agg(median_abs=('abs_error_s','median'),
          median_signed=('error_s','median'),hits=('hit_30s','sum'),separated=('blocks_separated','sum')))
    print(d.pivot(index='subject',columns='method',values='error_s').round(1).to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[2] / 'data/WESAD')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    main(args.data,args.output,args.workers)
