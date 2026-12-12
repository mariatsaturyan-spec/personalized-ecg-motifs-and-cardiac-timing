"""Walk FLUSS cuts using two 30-second scores on either side."""
import argparse
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from WESAD_FLUSS_Five_Second_Walk import FS, STEP, WINDOW, participant_features, subject_segments


def walk(seed, limit, score):
    rows = []
    for cut in range(seed, limit+1, STEP):
        a,b,c,d = (score(cut+k*WINDOW) for k in (-2,-1,0,1))
        left,right = (a+b)/2,(c+d)/2
        rows.append(dict(cut_s=cut/FS,left_score=left,right_score=right,
                         left_first=a,left_second=b,right_first=c,right_second=d))
        if not np.isfinite([left,right]).all():
            return np.nan,'missing score',rows
        if right<=left:
            return cut/FS,'right score equal or lower',rows
    return np.nan,'end of recording',rows


def figure(d, trace, out):
    fig,(ax,zoom)=plt.subplots(1,2,figsize=(12,6.5),layout='constrained')
    y=np.arange(len(d))
    ax.barh(y,(d.annotated_onset_s-d.previous_task_end_s)/60,left=d.previous_task_end_s/60,
            height=.54,color='#e8ebef',label='Between labeled tasks')
    ax.scatter(d.annotated_onset_s/60,y,marker='|',s=105,c='#ad552f',label='Annotated onset')
    ax.scatter(d.cut_30s_s/60,y,marker='o',s=45,facecolors='none',edgecolors='#355c9c',label='30 s per side')
    ax.scatter(d.cut_60s_s/60,y,marker='D',s=22,c='#14786a',label='60 s per side')
    ax.set(yticks=y,yticklabels=d.subject,xlim=(0,70),ylim=(len(y)-.4,-.7),
           xlabel='Minutes from baseline start',title='All participants')
    ax.legend(loc='upper left',fontsize=8,frameon=False)
    s=trace[trace.subject.eq('S15')]
    t=s.cut_s-s.cut_s.iloc[0]
    zoom.plot(t,s.left_score,'o-',color='#355c9c',label='60 s before')
    zoom.plot(t,s.right_score,'D-',color='#14786a',label='60 s after')
    zoom.set(xlabel='Seconds moved from the initial FLUSS cut',ylabel='Mean stress score',ylim=(0,1),
             title='S15 · scores at each step')
    zoom.legend(loc='best',fontsize=9,frameon=False)
    for a in (ax,zoom):
        a.grid(alpha=.16)
        for side in ('top','right'):
            a.spines[side].set_visible(False)
    fig.suptitle('Five-second FLUSS search with 60 seconds per side',weight='bold',fontsize=17)
    fig.savefig(out/'WESAD_FLUSS_One_Minute_Walk.png',dpi=175,facecolor='white')
    plt.close(fig)


def main(data,out):
    root=Path(__file__).resolve().parent
    refs=pd.read_csv(data/'reference.csv').set_index('subject')
    windows=pd.read_csv(data.parent/'complete_validation'/'computed_features.csv')
    training=windows[windows.Split.eq('calibration')]
    timeline=pd.read_csv(data/'condition_timeline.csv')
    old=pd.read_csv(root/'WESAD_FLUSS_Five_Second_Walk.csv').set_index('subject')
    spans=sorted(subject_segments(timeline),key=lambda s:int(s[0][1:]))
    features={s:participant_features(data,s,int(refs.loc[s,'start_sample']),training[training.Subject.eq(s)])
              for s,*_ in spans}
    rows,steps=[],[]
    for subject,start,control,onset,end,_ in spans:
        others=[p for s,p in features.items() if s!=subject]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000))
        model.fit(np.concatenate([p[0] for p in others]),np.concatenate([p[1] for p in others]))

        @lru_cache(maxsize=None)
        def score(rel):
            x=features[subject][2](start+rel)
            return model.predict_proba(x[None])[0,1] if np.isfinite(x).all() else np.nan

        row=old.loc[subject]
        seed=round(row.fluss_cut_s*FS)
        assert seed>=2*WINDOW
        np.testing.assert_allclose([score(seed-WINDOW),score(seed)],
                                   [row.initial_left_score,row.initial_right_score],atol=1e-6,rtol=0)
        cut,reason,trace=walk(seed,end-start-2*WINDOW,score)
        assert all(t['right_score']>t['left_score'] for t in trace[:-1])
        if np.isfinite(cut):
            assert trace[-1]['right_score']<=trace[-1]['left_score']
        truth=(onset-start)/FS
        rows.append(dict(subject=subject,initial_fluss_cut_s=seed/FS,cut_30s_s=row.stop_cut_s,
                         cut_60s_s=cut,annotated_onset_s=truth,previous_task_end_s=(control-start)/FS,
                         initial_error_s=seed/FS-truth,error_30s_s=row.stop_cut_s-truth,error_60s_s=cut-truth,
                         moved_60s_s=cut-seed/FS,stop_reason=reason))
        steps.extend(dict(subject=subject,step=i,**entry) for i,entry in enumerate(trace))
    d=pd.DataFrame(rows)
    trace=pd.DataFrame(steps)
    assert len(d)==15
    d.to_csv(out/'WESAD_FLUSS_One_Minute_Walk.csv',index=False,float_format='%.8f')
    trace.to_csv(out/'WESAD_FLUSS_One_Minute_Steps.csv',index=False,float_format='%.10f')
    figure(d,trace,out)
    print(d.round(2).to_string(index=False))
    for col in ['initial_error_s','error_30s_s','error_60s_s']:
        err=d[col].abs()
        print(col,'returned',err.count(),'median',err.median(),'hits',err.le(30).sum())
    delta=d.error_60s_s.abs()-d.error_30s_s.abs()
    print('Versus 30 seconds: closer',sum(delta<-1e-7),'same',sum(abs(delta)<=1e-7),'farther',sum(delta>1e-7))
    print(trace[trace.subject.eq('S15')].iloc[[0,-1]].round(5).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[2] / 'data/WESAD')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    main(args.data,args.output)
