"""Compare identical sample-level paper-reproduction scores with two calibration rules."""
import argparse
import numpy as np
import pandas as pd
from scipy.signal import butter,filtfilt
from motifs import FS,BASE,WORK,OUT,HERE
from features import profiles
from evaluate import STATS,metrics

def preprocess(x):
    b,a=butter(3,[.5/(FS/2),45/(FS/2)],btype="bandpass")
    filt=filtfilt(b,a,x)
    return (filt-filt.mean())/filt.std()

def scores(x,bank):
    d=np.minimum.reduce(list(profiles(x,bank)))/np.sqrt(bank.shape[1])
    aligned=np.full(len(x),np.nan)
    aligned[:len(d)]=d
    vals=pd.Series(aligned).rolling(3*FS,min_periods=1).mean().to_numpy()
    assert np.isfinite(vals).all()
    return vals

def choose_threshold(b,s,sign):
    b=sign*b;s=sign*s
    qs=np.arange(50,100)
    cut=np.percentile(b,qs)
    fp=len(b)-np.searchsorted(np.sort(b),cut,side="right")
    tp=len(s)-np.searchsorted(np.sort(s),cut,side="right")
    vals=2*tp/(tp+fp+len(s))
    i=int(np.argmax(vals))
    return dict(sign=sign,percentile=int(qs[i]),threshold=float(cut[i]),calibration_F1=vals[i])

def main(participants=None):
    # Earlier Untitled4 saved the actual CPU-selected motif starts and rounded
    # scores. This is the benchmark Maria reported. The later V2 GPU cache has
    # different tied motif occurrences for some participants.
    original=pd.read_csv(HERE/"historical_reference.csv").set_index("Subject")
    rows=[]
    for sub,prior in original.iterrows():
        if participants and sub not in participants: continue
        with np.load(WORK/"historical_raw"/f"{sub}.npz") as a:
            b,s=preprocess(a["baseline"]),preprocess(a["stress"])
        r=300*FS;c=180*FS
        positions=[int(i) for i in prior.positions.split()]
        assert len(positions)==5 and min(positions)>=0 and max(positions)+1050<=r
        bank=np.stack([b[i:i+1050] for i in positions])
        bc,sc=scores(b[r:r+c],bank),scores(s[:c],bank)
        high,low=choose_threshold(bc,sc,1),choose_threshold(bc,sc,-1)
        joint=high if high["calibration_F1"]>=low["calibration_F1"] else low
        assert high["percentile"]==int(prior.Percentile)
        np.testing.assert_allclose(high["calibration_F1"],prior.Calibration_F1,atol=5.1e-5,rtol=0)
        bt,st=scores(b[r+c:],bank),scores(s[c:],bank)
        n=min(len(bt),len(st))
        # The historical code truncated signals BEFORE calculating MASS and
        # smoothing. Truncating a precomputed score changes the end of the baseline.
        bb=scores(b[r+c:r+c+n],bank) if n<len(bt) else bt
        ss=scores(s[c:c+n],bank) if n<len(st) else st
        for prefix,bl,sl in [("Balanced prefixes",bb,ss),("Natural lengths",bt,st)]:
            y=np.r_[np.zeros(len(bl),int),np.ones(len(sl),int)]
            p=np.r_[bl,sl]
            for name,choice in [("Paper upper tail",high),("Calibration-selected tail",joint)]:
                sig=p*choice["sign"]
                vals=metrics(y,sig,sig>choice["threshold"])
                if prefix=="Balanced prefixes" and name=="Paper upper tail":
                    for a in ("F1","Accuracy","Precision","Recall"):
                        np.testing.assert_allclose(vals[a],prior[a],atol=5.1e-5,rtol=0)
                rows.append(dict(Subject=sub,Protocol=prefix,Model=name,**choice,**vals,n_baseline=len(bl),n_stress=len(sl)))
        print(sub,flush=True)
    data=pd.DataFrame(rows)
    if participants is None:
        assert len(data)==60
        data.to_csv(OUT/"historical_participant_metrics.csv",index=False)
        data.groupby(["Protocol","Model"])[STATS].mean().to_csv(OUT/"historical_metrics.csv")
        published={"S2":.879,"S3":.862,"S4":.750,"S5":.789,"S6":.752,"S7":.472,"S8":.047,
                   "S9":.408,"S10":.860,"S11":.608,"S13":.329,"S14":.863,"S15":.569,"S16":.892,"S17":.618}
        parity=data[(data.Protocol=="Balanced prefixes")&(data.Model=="Paper upper tail")][["Subject","F1"]].copy()
        parity["published_F1_3dp"]=parity.Subject.map(published)
        parity["absolute_difference"]=abs(parity.F1-parity.published_F1_3dp)
        parity["early_notebook_F1_4dp"]=parity.Subject.map(original.F1)
        parity["early_notebook_F1_absolute_difference"]=abs(parity.F1-parity.early_notebook_F1_4dp)
        parity.to_csv(OUT/"historical_published_check.csv",index=False)
        effect=[]
        for name,g in data.groupby("Protocol"):
            m=g.pivot(index="Subject",columns="Model",values="F1")
            d=m["Calibration-selected tail"]-m["Paper upper tail"]
            rng=np.random.default_rng(90517);n=len(d)
            ci=np.quantile(d.to_numpy()[rng.integers(0,n,(20000,n))].mean(1),[.025,.975])
            effect.append(dict(Protocol=name,delta_F1=d.mean(),CI_low=ci[0],CI_high=ci[1],
                               better=sum(d>1e-12),same=sum(d.abs()<=1e-12),worse=sum(d< -1e-12)))
        pd.DataFrame(effect).to_csv(OUT/"historical_paired.csv",index=False)
    else: print(data[["Subject","Protocol","Model","F1","AUROC","sign"]].to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--subjects",nargs="+")
    main(ap.parse_args().subjects)
