"""Compare FLUSS cuts with and without cross-participant stress confirmation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from WESAD_FLUSS_Grid import subject_segments
from WESAD_FLUSS_Full_Span import FS, M, corrected_arc_curve, profile_index

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'WESAD/source/research/experiment'))
from features import profiles

HOP = 70
WINDOW = 30 * FS
STEP = 10 * FS
EDGE = 90 * FS
NUM_CANDIDATES = 10
CANDIDATE_SEPARATION = 120 * FS


def extract(job):
    data, info, reference_start, training = job
    subject, start, last_control, onset, end, amusement = info
    ecg = np.load(data/'processed_ecg'/f'{subject}_ecg.npy', mmap_mode='r')
    peaks = np.load(data/'rpeaks'/f'{subject}_peaks.npy')
    with np.load(data/'zhanna_comparisons/v3_fair_30second'/f'{subject}_motifs.npz') as file:
        motifs = file['motifs']

    @lru_cache(maxsize=None)
    def raw_features(left):
        right = left+WINDOW
        points = peaks[np.searchsorted(peaks,left):np.searchsorted(peaks,right)]
        rr = np.diff(points)/FS
        hrv = np.sqrt(np.mean(np.diff(rr)**2)) if len(rr)>=4 else 0
        if hrv<=0:
            return np.full(3,np.nan)
        nearest = np.minimum.reduce(list(profiles(ecg[left:right],motifs))).mean()
        return np.array([nearest,60/rr.mean(),np.log(hrv)])

    base = np.stack([raw_features(i) for i in range(reference_start,reference_start+10*WINDOW,WINDOW)])
    assert np.isfinite(base).all()
    median = np.median(base,axis=0)
    mad = np.maximum(1e-6,1.4826*np.median(abs(base-median),axis=0))

    def normalize(raw):
        return (raw-median)/mad

    idx = training[training.Subject.eq(subject)]
    train = normalize(np.stack([raw_features(int(left)) for left in idx.Start]))
    assert len(train)==32 and np.isfinite(train).all()

    cac, _ = corrected_arc_curve(profile_index(ecg[start:end],HOP),HOP)
    centers = np.arange(len(cac))*HOP+M//2
    eligible = (centers>=EDGE)&(centers<=(end-start-EDGE))
    work = np.where(eligible,cac,np.inf)
    candidates = []
    for _ in range(NUM_CANDIDATES):
        k = int(work.argmin())
        assert np.isfinite(work[k])
        candidates.append((int(centers[k]),float(cac[k])))
        work[abs(centers-centers[k])<CANDIDATE_SEPARATION] = np.inf

    scheduled = np.arange(EDGE,end-start-EDGE+1,STEP)
    # Three nonoverlapping windows immediately before and after each cut.
    offsets = np.arange(-3,3)*WINDOW
    all_cuts = set(scheduled).union(cut for cut,_ in candidates)
    window_starts = sorted({start+cut+offset for cut in all_cuts for offset in offsets})
    features = {left:normalize(raw_features(left)) for left in window_starts}
    cuts = sorted(all_cuts)
    x = np.stack([[features[start+cut+offset] for offset in offsets] for cut in cuts])

    return (info, train, idx.Label.to_numpy(), np.array(cuts), x, dict(candidates))


def confirm(probabilities):
    pre, post = probabilities[:,:3], probabilities[:,3:]
    rise = np.median(post,axis=1)-np.median(pre,axis=1)
    accepted = (rise>0)&((post>=.5).sum(axis=1)>=2)&((pre>=.5).sum(axis=1)<=1)
    return rise,accepted


def score(subject_data):
    comparisons, details = [], []
    for i,(info,_,_,cuts,windows,candidates) in enumerate(subject_data):
        subject,start,control,onset,end,amusement = info
        other = [p for j,p in enumerate(subject_data) if j!=i]
        model = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000))
        model.fit(np.concatenate([p[1] for p in other]),np.concatenate([p[2] for p in other]))
        probabilities = np.full(windows.shape[:2],np.nan)
        valid = np.isfinite(windows).all(axis=(1,2))
        probabilities[valid] = model.predict_proba(windows[valid].reshape(-1,3))[:,1].reshape(-1,6)
        rise, accepted = confirm(probabilities)
        is_fluss = np.isin(cuts,list(candidates))
        regular = (cuts-EDGE)%STEP==0
        options = {}
        for name,allowed in (('Stress score only',regular),('FLUSS + stress confirmation',is_fluss)):
            eligible = np.flatnonzero(accepted&allowed)
            options[name]=float(cuts[eligible[rise[eligible].argmax()]]/FS) if len(eligible) else np.nan
        options['FLUSS only'] = next(iter(candidates))/FS
        options['75% clock'] = .75*(end-start)/FS
        true_onset=(onset-start)/FS
        control_end=(control-start)/FS
        for method,prediction in options.items():
            error=prediction-true_onset
            comparisons.append(dict(subject=subject,amusement_first=amusement,method=method,
                                    control_end_s=control_end,onset_s=true_onset,span_s=(end-start)/FS,
                                    cut_s=prediction,error_s=error,abs_error_s=abs(error),
                                    hit_30s=abs(error)<=30,separates=control_end<=prediction<=true_onset))
        for j in np.flatnonzero(is_fluss):
            cut=int(cuts[j])
            details.append(dict(subject=subject,cut_s=cut/FS,arc_score=candidates[cut],
                                prob_before=np.median(probabilities[j,:3]),prob_after=np.median(probabilities[j,3:]),
                                score_rise=rise[j],eligible=bool(accepted[j])))
    return pd.DataFrame(comparisons),pd.DataFrame(details)


def plot(results,out):
    fig,axes=plt.subplots(1,3,figsize=(14,6.8),sharex=True,sharey=True,layout='constrained')
    for ax,method in zip(axes,['FLUSS only','Stress score only','FLUSS + stress confirmation']):
        rows=results[results.method.eq(method)]
        y=np.arange(len(rows))
        ax.barh(y,(rows.onset_s-rows.control_end_s)/60,left=rows.control_end_s/60,height=.55,
                color='#e8ebef',label='Between labeled blocks')
        ax.scatter(rows.onset_s/60,y,c='#a8502c',marker='|',s=120,label='Annotated onset')
        ax.scatter(rows.cut_s/60,y,c='#147b6a',marker='D',s=29,label='Predicted cut')
        for j,row in enumerate(rows.itertuples()):
            if not np.isfinite(row.cut_s):
                ax.text(2,j,'No cut',va='center',color='#617285',fontsize=8)
        ax.set(title=method,yticks=y,yticklabels=rows.subject,xlim=(0,70),ylim=(len(y)-.4,-.7),
               xlabel='Minutes from baseline start')
        ax.grid(axis='x',alpha=.17)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc='outside lower center',frameon=False)
    fig.suptitle('Stress onset estimates with and without FLUSS candidates',weight='bold',fontsize=17)
    fig.savefig(out/'WESAD_FLUSS_Hybrid.png',dpi=180,facecolor='white')
    plt.close(fig)


def main(data,out,workers):
    timeline=pd.read_csv(data/'condition_timeline.csv')
    refs=pd.read_csv(data/'reference.csv').set_index('subject')
    windows=pd.read_csv(data.parent/'complete_validation'/'computed_features.csv')
    training=windows[windows.Split.eq('calibration')][['Subject','Label','Start']]
    spans=sorted(subject_segments(timeline),key=lambda a:int(a[0][1:]))
    assert len(spans)==15
    with ProcessPoolExecutor(max_workers=workers) as pool:
        inputs=list(pool.map(extract,[(data,r,int(refs.loc[r[0],'start_sample']),training) for r in spans]))
    results, candidates = score(inputs)
    assert len(results)==60 and len(candidates)==150
    results.to_csv(out/'WESAD_FLUSS_Hybrid_Results.csv',index=False,float_format='%.6f')
    candidates.to_csv(out/'WESAD_FLUSS_Hybrid_Candidates.csv',index=False,float_format='%.6f')
    plot(results,out)
    print(results.groupby('method').agg(cuts=('cut_s','count'),hits=('hit_30s','sum'),
          median_abs=('abs_error_s','median'),median_signed=('error_s','median'),separation=('separates','sum')))
    print(results.round(1).pivot(index='subject',columns='method',values='error_s').to_string())
    print(candidates.groupby('subject').eligible.sum().to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[2] / 'data/WESAD')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    main(args.data,args.output,args.workers)
