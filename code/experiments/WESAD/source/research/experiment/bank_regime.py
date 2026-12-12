"""Exploratory MP bank aggregation and local FLUSS pilot on saved WESAD ECG."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from features import profiles

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results" / "mp_bank_regime"
OUT.mkdir(exist_ok=True)
FS = 700

def bank_scores(subject):
    rows = pd.read_csv(DATA / "mp_hrv_combined_features.csv")
    rows = rows[rows.Subject.eq(subject)].copy()
    with np.load(DATA / "zhanna_comparisons/v3_fair_30second" / f"{subject}_motifs.npz") as f:
        bank = f["motifs"]
    x = np.load(DATA / "processed_ecg" / f"{subject}_ecg.npy", mmap_mode="r")
    m = bank.shape[1]
    for (split, label), group in rows.groupby(["Split", "Label"], sort=False):
        origin, end = int(group.Start.min()), int(group.End.max())
        distances = np.stack(list(profiles(x[origin:end], bank)))
        # Previously used MP: samplewise nearest motif followed by 3-s smoothing.
        for name, dist in {"nearest":distances.min(axis=0),
                           "second_nearest":np.partition(distances,1,axis=0)[1],
                           "median_five":np.median(distances,axis=0)}.items():
            aligned = np.full(end-origin,np.nan)
            aligned[:len(dist)] = dist / np.sqrt(m)
            smoothed = pd.Series(aligned).rolling(3*FS,min_periods=1).mean().to_numpy()
            for r in group.itertuples():
                rows.loc[r.Index,name] = np.nanmean(smoothed[int(r.Start-origin):int(r.End-origin)])
    np.testing.assert_allclose(rows.nearest, rows.MP_Score, atol=1e-8,rtol=0)
    return rows

def bank_metrics(rows):
    out=[]
    for name in ("nearest","second_nearest","median_five"):
        for hr in (False, True):
            columns=[name]+(["Delta_HR","Delta_logRMSSD"] if hr else [])
            train,test=rows[rows.Split.eq("calibration")],rows[rows.Split.eq("test")]
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=42))
            model.fit(train[columns],train.Label)
            scores=model.predict_proba(test[columns])[:,1]
            out.append(dict(Subject=rows.Subject.iloc[0], bank_rule=name, with_HRV=hr,
                            test_windows=len(test),F1=f1_score(test.Label,scores>=.5),
                            AUROC=roc_auc_score(test.Label,scores)))
    return out

def regime_pilot(subject, conditions=("Stress","Amusement"), flank_seconds=120):
    import stumpy
    from stumpy import config
    config.STUMPY_THREADS_PER_BLOCK = 64
    x=np.load(DATA/"processed_ecg"/f"{subject}_ecg.npy",mmap_mode="r")
    timeline=pd.read_csv(DATA/"condition_timeline.csv")
    rows=[]; curves=[]
    for condition in conditions:
        for interval in timeline[(timeline.Subject==subject)&(timeline.Condition==condition)].itertuples():
            boundary=int(round(interval.Start_Min*60*FS))
            a=boundary-flank_seconds*FS;b=boundary+flank_seconds*FS
            if a<0 or b>len(x):continue
            # Anti-aliased 700 -> 35 Hz: retains gross ECG dynamics, not full morphology.
            wave=resample_poly(np.asarray(x[a:b],dtype=float),1,20)
            m=int(1.5*35)
            mp=stumpy.stump(wave,m)
            cac,locations=stumpy.fluss(mp[:,1].astype(np.int64),m,n_regimes=2)
            center=len(wave)//2
            detected=int(locations[0])
            rows.append(dict(Subject=subject,Condition=condition,boundary_min=interval.Start_Min,
                             predicted_offset_seconds=(detected-center)/35,
                             abs_error_seconds=abs(detected-center)/35,
                             within_30_seconds=abs(detected-center)<=30*35,
                             cac_at_prediction=float(cac[detected])))
            curves.append(pd.DataFrame(dict(Subject=subject,Condition=condition,
                                            relative_seconds=(np.arange(len(cac))-center)/35,CAC=cac)))
    return rows,curves

if __name__=="__main__":
    subjects=sys.argv[1:] or ["S2"]
    rows=[];metrics=[]
    for subject in subjects:
        score=bank_scores(subject);rows.append(score);metrics+=bank_metrics(score);print('Bank',subject,flush=True)
    pd.concat(rows).to_csv(OUT/"bank_features.csv",index=False)
    pd.DataFrame(metrics).to_csv(OUT/"bank_metrics.csv",index=False)
    pilots=[];curves=[]
    for subject in subjects[:3]:
        r,c=regime_pilot(subject);pilots+=r;curves+=c;print('FLUSS',subject,flush=True)
    pd.DataFrame(pilots).to_csv(OUT/"fluss_pilot.csv",index=False)
    pd.concat(curves).to_csv(OUT/"cac_curves.csv",index=False)
    print(pd.DataFrame(metrics).groupby(['bank_rule','with_HRV'])[['F1','AUROC']].mean())
    print(pd.DataFrame(pilots).to_string(index=False))
