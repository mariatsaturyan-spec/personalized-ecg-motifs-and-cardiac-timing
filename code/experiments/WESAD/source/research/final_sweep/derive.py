from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis
ROOT=Path('research')
sys.path.insert(0,str(ROOT/'experiment'))
from motifs import exact_profile,choose
from features import subject_scores
OUT=ROOT/'final_sweep'
D=ROOT/'data'
W=pd.read_csv(ROOT/'results/window_features.csv')
T=pd.read_csv(D/'condition_timeline.csv')
def quality(x,p):
    rr=np.diff(p)/700
    hr=60/np.mean(rr) if len(rr) else 0
    timing=len(rr)>=2 and 40<=hr<=180 and max(rr)<3 and max(rr)/min(rr)<2.2
    corr=0.
    if len(rr)>=2:
        width=int(np.median(np.diff(p))); starts=p-width//2
        starts=starts[(starts>=0)&(starts+width<=len(x))]
        if len(starts)>=3 and width>=2:
            beats=np.array([x[i:i+width] for i in starts]); temp=beats.mean(0)
            if temp.std()>1e-10 and np.all(beats.std(1)>1e-10):
                corr=np.mean(((beats-beats.mean(1)[:,None])/beats.std(1)[:,None])*((temp-temp.mean())/temp.std()))
    return timing,corr
def stats(x,p):
    f,s=welch(x,fs=700,nperseg=4096)
    def power(a,b):
        k=(f>=a)&(f<=b);return np.trapezoid(s[k],f[k])
    ps=power(5,15)/power(5,40);bs=1-power(0,1)/power(0,40);ku=kurtosis(x,fisher=False,bias=False)
    hr=60*700/np.diff(p).mean() if len(p)>=2 else 0
    bad=(not (.4<=ps<=.8)) if 60<=hr<=130 else (not (.3<=ps<=.7)) if 130<hr<=160 else False
    spec=int(bad)+int(ku<=5)+int(bs<.9)<2
    q=[quality(x[i:i+7000],p[(p>=i)&(p<i+7000)]-i) for i in range(0,len(x),7000)]
    return dict(spectral=int(spec),ps=ps,bs=bs,kurt=ku,timing=np.mean([a for a,b in q]),corr=np.mean([b for a,b in q]),**{'pass'+str(v):np.mean([a and b>=v/100 for a,b in q]) for v in (55,66,80)})
if __name__=='__main__':
    allrows=[]
    for sub,g in W.groupby('Subject'):
        ecg=np.load(D/'processed_ecg'/f'{sub}_ecg.npy',mmap_mode='r'); peaks=np.load(D/'rpeaks'/f'{sub}_peaks.npy')
        med=T[(T.Subject==sub)&(T.Condition=='Meditation')].sort_values('Start_Min').iloc[0]
        a=round(med.Start_Min*60*700); x=ecg[a:a+210000]; assert med.Duration_Min>=5
        pos=choose(exact_profile(x,1050),1050);bank=np.stack([x[i:i+1050] for i in pos]); feats=subject_scores(g,ecg,peaks,bank,ks=(5,),want_strict=False)
        for row in g.itertuples():
            p=peaks[(peaks>=row.Start)&(peaks<row.End)]-row.Start
            allrows.append(dict(Subject=sub,Start=row.Start,med=feats.loc[row.Index,'phase5']/np.sqrt(1050),med_ref_start=a,**stats(ecg[row.Start:row.End],p)))
        print(sub,flush=True)
    pd.DataFrame(allrows).to_csv(OUT/'derived.csv',index=False)
