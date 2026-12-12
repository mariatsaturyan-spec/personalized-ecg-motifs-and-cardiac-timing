"""Compute fixed and rate-adapted motif features on the frozen WESAD windows."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import oaconvolve, resample_poly
from motifs import BASE, OUT, FS, rolling_stats

KEY=["Subject","Split","Label","Start","End"]
STRICT=BASE/"beat_synchronous/option_a_strict"
V3=BASE/"zhanna_comparisons/v3_fair_30second"


def profiles(segment, motifs):
    x=np.asarray(segment,dtype=np.float64)
    x=x-x.mean()
    m=motifs.shape[1]
    _, inv=rolling_stats(x,m)
    for motif in motifs:
        q=motif-motif.mean()
        corr=oaconvolve(x,q[::-1],mode="valid")*inv/np.linalg.norm(q)
        if np.max(np.abs(corr))>1+1e-6:
            raise ValueError("Correlation outside its feasible range")
        yield np.sqrt(2*np.maximum(0,1-np.minimum(corr,1.)))


def aggregate(md, rows, peaks, origin, length, m, want_phase=True, want_strict=True):
    if want_phase:
        aligned=np.full(length,np.nan)
        aligned[:len(md)]=md
        smooth=pd.Series(aligned).rolling(3*FS,min_periods=1).mean().to_numpy()
    phase, strict=[],[]
    for r in rows.itertuples():
        a=int(r.Start-origin)
        b=int(r.End-origin)
        if want_phase:
            phase.append(float(np.nanmean(smooth[a:b])))
        if want_strict:
            p=peaks[np.searchsorted(peaks,r.Start):np.searchsorted(peaks,r.End)]-origin
            stop=b-m+1
            vals=[md[max(a,int(left)):min(int(right),stop)].min()
                  for left,right in zip(p[:-1],p[1:]) if max(a,left)<min(right,stop)]
            if not vals:
                raise ValueError(f"No complete RR candidates in {r.Subject}: {r.Start}")
            strict.append(float(np.mean(vals)))
    return phase,strict


def transform(x,mode):
    if mode=="gain_offset": return 1000*x+25
    if mode=="polarity": return -x
    if mode=="256_roundtrip":
        return resample_poly(resample_poly(x,64,175),175,64)[:len(x)]
    if mode=="clean": return x
    raise ValueError(mode)


def subject_scores(wins,ecg,peaks,motifs,ks=(5,),mode="clean",want_phase=True,want_strict=True):
    """Compute each segment once. Strict RR slices exclude any cross-window match."""
    m=motifs.shape[1]
    out=wins[KEY].copy()
    for _,g in wins.groupby(["Split","Label"],sort=False):
        start,end=int(g.Start.min()),int(g.End.max())
        x=transform(np.asarray(ecg[start:end], dtype=float),mode)
        minimum=None
        for k,dist in enumerate(profiles(x,motifs[:max(ks)]),1):
            minimum=dist if minimum is None else np.minimum(minimum,dist)
            if k in ks:
                phase,strict=aggregate(minimum,g,peaks,start,len(x),m,want_phase,want_strict)
                if want_phase: out.loc[g.index,f"phase{k}"]=phase
                if want_strict: out.loc[g.index,f"strict{k}"]=strict
    return out


def main():
    feats=pd.read_csv(BASE/"mp_hrv_combined_features.csv")
    verify=pd.read_csv(STRICT/"option_a_strict_features.csv")
    wins=pd.read_csv(BASE/"windows.csv").rename(columns={"subject":"Subject","split":"Split","label":"Label","start_sample":"Start","end_sample":"End"})
    assert len(feats)==len(verify)==len(wins)==1057
    w=wins[KEY].merge(feats,on=KEY,validate="one_to_one").merge(verify[KEY+["RR_MP_Score"]],on=KEY,validate="one_to_one")
    assert len(w)==1057 and w.Subject.nunique()==15
    refs=pd.read_csv(BASE/"reference.csv").set_index("subject")
    result=[];devices=[];checks=[]
    for sub,rows in w.groupby("Subject",sort=False):
        cal=rows[rows.Split.eq("calibration")]
        test=rows[rows.Split.eq("test")]
        assert len(cal)==32 and cal.groupby("Label").size().eq(16).all()
        assert set(cal.Label)==set(test.Label)=={0,1}
        assert not rows.duplicated(KEY).any() and (rows.End-rows.Start).eq(30*FS).all()
        for _,g in test.groupby("Label"):
            starts=g.Start.sort_values().to_numpy()
            assert (np.diff(starts)>=30*FS).all()
        for lab,g in cal.groupby("Label"):
            assert g.End.max()<=test[test.Label.eq(lab)].Start.min()
        assert refs.loc[sub,"end_sample"]<=cal.loc[cal.Label.eq(0),"Start"].min()
        ecg=np.load(BASE/"processed_ecg"/f"{sub}_ecg.npy",mmap_mode="r")
        peaks=np.load(BASE/"rpeaks"/f"{sub}_peaks.npy")
        assert np.all(np.diff(peaks)>0)
        row_data=rows.copy()
        for length,path in [("fixed",V3/f"{sub}_motifs.npz"),("adaptive",OUT/"adaptive_motifs"/f"{sub}.npz")]:
            with np.load(path) as f:
                bank=f["motifs"]
                for pos,motif in zip(f["positions"],bank):
                    start=refs.loc[sub,"start_sample"]+int(pos)
                    end=start+len(motif)
                    assert end<=refs.loc[sub,"end_sample"]
                    np.testing.assert_allclose(ecg[start:end],motif,atol=1e-8,rtol=1e-8)
            fs=subject_scores(rows,ecg,peaks,bank,(1,3,5))
            for c in fs.columns.difference(KEY): row_data[f"{length}_{c}"]=fs[c]
            if length=="fixed":
                m=bank.shape[1]
                errors={}
                for name,col in [("phase5","MP_Score"),("strict5","RR_MP_Score")]:
                    errors[name]=float(np.max(np.abs(fs[name]/np.sqrt(m)-rows[col])))
                    np.testing.assert_allclose(fs[name]/np.sqrt(m),rows[col],atol=1e-8,rtol=0)
                checks.append(dict(Subject=sub,windows=len(rows),**errors))
                for mode in ("gain_offset","polarity","256_roundtrip"):
                    d=subject_scores(test,ecg,peaks,bank,(5,),mode,want_phase=False)
                    d["transformation"]=mode
                    devices.append(d)
        result.append(row_data)
        print(sub,flush=True)
    full=pd.concat(result,ignore_index=True)
    assert full.notna().all().all()
    full.to_csv(OUT/"window_features.csv",index=False)
    pd.concat(devices,ignore_index=True).to_csv(OUT/"device_features.csv",index=False)
    pd.DataFrame(checks).to_csv(OUT/"score_reproduction.csv",index=False)


if __name__=="__main__":
    main()
