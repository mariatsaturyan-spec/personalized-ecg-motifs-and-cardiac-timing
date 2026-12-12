"""Evaluate motif eligibility, fidelity, coverage and frozen-model stress decisions."""
import numpy as np
import pandas as pd
from features import BASE,OUT,FS,KEY,subject_scores
from evaluate import HRV,STATS,fit,metrics
from gates import quality_windows,standardize,WINDOW
from motifs import exact_profile,check_reference_algorithm

NAMES={"ungated":None,"spectral":"spectral_pass","timing":"timing_pass",
       "full":"full_pass","full_both":"full_pass"}

def eligible(flags,n,m):
    keep=np.repeat(flags,WINDOW)
    assert len(keep)==n
    prefix=np.r_[0,np.cumsum(keep,dtype=int)]
    return prefix[m:]-prefix[:-m]==m


def pick(rank,allowed,m):
    chosen=[]
    for i in rank:
        i=int(i)
        if allowed[i] and all(abs(i-j)>m for j in chosen):
            chosen.append(i)
            if len(chosen)==5: break
    return chosen


def main():
    check_reference_algorithm()
    noise=BASE/"noise_robustness"
    references=pd.read_csv(BASE/"reference.csv")
    f=pd.read_csv(BASE/"mp_hrv_combined_features.csv")
    previous=pd.read_csv(noise/"original_sqi_motif_comparison/noise_classification_results.csv")
    cases=[]; windows=[]; locations=[]; audit=[];predictions=[]
    m=1050
    for row in references.itertuples():
        s=row.subject
        ecg=np.load(BASE/"processed_ecg"/f"{s}_ecg.npy",mmap_mode="r")
        clean=ecg[row.start_sample:row.end_sample]
        assert len(clean)==300*FS
        cleanwin=quality_windows(s,"Clean",clean)
        windows.append(cleanwin)
        peaks=np.load(BASE/"rpeaks"/f"{s}_peaks.npy")
        cal=f[(f.Subject==s)&(f.Split=="calibration")]
        test=f[(f.Subject==s)&(f.Split=="test")]
        cols=["MP_Score",*HRV]
        mdl=fit(cal[cols],cal.Label)
        for cond in ("bw_0dB","ma_0dB","em_0dB"):
            noisy=np.load(noise/f"{s}_{cond}.npy")
            pr=np.load(noise/"original_sqi_motif_comparison"/f"{s}_{cond}_profile.npy")
            assert pr.shape==(len(clean)-m+1,) and np.isfinite(pr).all()
            win=quality_windows(s,cond,noisy)
            windows.append(win)
            # Preserve the exact historical ranking when profile endpoints tie.
            ranking=np.argsort(pr,kind="quicksort")
            priority=np.empty_like(ranking)
            priority[ranking]=np.arange(len(ranking))
            source=noise/"original_sqi_motif_comparison"/f"{s}_{cond}.npz"
            with np.load(source) as z:
                archived={"ungated":z["without_positions"],"spectral":z["with_positions"]}
            cache={}
            for method,column in NAMES.items():
                allow=np.ones(len(pr),bool) if column is None else eligible(win[column].to_numpy(),len(clean),m)
                rank=ranking
                if method=="full_both" and allow.any():
                    matched=exact_profile(noisy,m,valid=allow)
                    allow=allow&np.isfinite(matched)
                    rank=np.flatnonzero(allow)
                    rank=rank[np.lexsort((priority[rank],np.round(matched[rank],9)))]
                chosen=pick(rank,allow,m)
                if method in archived:
                    # The original control is defined by its saved motif occurrences.
                    # Equal profile distances can sort differently across CPU builds.
                    frozen=[int(i) for i in archived[method]]
                    assert len(frozen)==5 and all(0<=i<len(pr) and allow[i] for i in frozen)
                    assert np.all(np.diff(sorted(frozen))>m)
                    if set(chosen)!=set(frozen):
                        chosen=frozen
                entry=dict(Subject=s,Condition=cond,Method=method,
                           motifs=len(chosen),complete=len(chosen)==5,
                           accepted_fraction=(1 if column is None else float(win[column].mean())))
                for j,idx in enumerate(chosen):
                    difference=standardize(noisy[idx:idx+m])-standardize(clean[idx:idx+m])
                    locations.append(dict(Subject=s,Condition=cond,Method=method,rank=j+1,start=idx,
                                          distortion=np.sqrt(np.mean(difference**2))))
                if len(chosen)==5:
                    bank=np.array([noisy[i:i+m] for i in chosen])
                    key=tuple(sorted(chosen))
                    if key not in cache:
                        scored=subject_scores(test,ecg,peaks,bank,ks=(5,),want_strict=False)
                        X=test[cols].copy()
                        X["MP_Score"]=scored.phase5/np.sqrt(m)
                        cache[key]=mdl.predict_proba(X)[:,1]
                    p=cache[key]
                    entry.update(metrics(test.Label,p,p>=.5))
                    entry["mean_distortion"]=float(np.mean([v["distortion"] for v in locations[-5:]]))
                    pp=test[KEY].copy()
                    pp["Condition"]=cond;pp["Method"]=method;pp["Score"]=p;pp["Prediction"]=(p>=.5).astype(int)
                    predictions.append(pp)
                    if method in ["ungated","spectral"]:
                        arch="Without SQI" if method=="ungated" else "With SQI"
                        prev=previous[(previous.Subject==s)&(previous.Condition==cond)&(previous.Method==arch)]
                        assert len(prev)==1
                        audit.append(dict(Subject=s,Condition=cond,Method=method,F1_abs_diff=abs(entry["F1"]-prev.F1.iloc[0])))
                        assert audit[-1]["F1_abs_diff"]<1e-8
                cases.append(entry)
        print(s,flush=True)
    cases=pd.DataFrame(cases)
    assert len(cases)==15*3*len(NAMES)
    windows=pd.concat(windows,ignore_index=True)
    assert len(windows)==15*4*30
    cases.to_csv(OUT/"quality_cases.csv",index=False)
    pd.DataFrame(locations).to_csv(OUT/"quality_motif_positions.csv",index=False)
    windows.to_csv(OUT/"quality_windows.csv",index=False)
    pd.DataFrame(audit).to_csv(OUT/"quality_archive_check.csv",index=False)
    pd.concat(predictions,ignore_index=True).to_csv(OUT/"quality_predictions.csv",index=False)
    win=windows.groupby("condition")[["spectral_pass","timing_pass","full_pass"]].mean()
    win.to_csv(OUT/"quality_window_coverage.csv")
    res=[]
    for cond,g in cases.groupby("Condition"):
        control=g[g.Method=="ungated"].set_index("Subject")
        for method,group in g.groupby("Method"):
            valid=group[group.complete].set_index("Subject")
            c=control.loc[valid.index]
            res.append(dict(Condition=cond,Method=method,requested=len(group),covered=len(valid),
                            F1=valid.F1.mean(),ungated_F1_same_people=c.F1.mean(),
                            paired_delta_F1=(valid.F1-c.F1).mean(),
                            AUROC=valid.AUROC.mean(),paired_delta_AUROC=(valid.AUROC-c.AUROC).mean(),
                            distortion=valid.mean_distortion.mean(),
                            paired_delta_distortion=(valid.mean_distortion-c.mean_distortion).mean()))
    pd.DataFrame(res).to_csv(OUT/"quality_summary.csv",index=False)


if __name__=="__main__":
    main()
