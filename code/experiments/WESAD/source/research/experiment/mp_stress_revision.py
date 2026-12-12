"""Meaningful motif-bank mean comparison and stress-onset FLUSS audit."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from features import profiles

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'results/mp_stress_revision'
OUT.mkdir(parents=True, exist_ok=True)
FS = 700
SUBJECTS = ['S2','S3','S4','S5','S6','S7','S8','S9','S10','S11','S13','S14','S15','S16','S17']

def bank_scores(subject, source):
    rows = source[source.Subject.eq(subject)].copy()
    with np.load(DATA/'zhanna_comparisons/v3_fair_30second'/f'{subject}_motifs.npz') as data:
        bank = data['motifs']
    ecg = np.load(DATA/'processed_ecg'/f'{subject}_ecg.npy', mmap_mode='r')
    m = bank.shape[1]
    for _, group in rows.groupby(['Split','Label'], sort=False):
        origin, end = int(group.Start.min()), int(group.End.max())
        distances = np.stack(list(profiles(ecg[origin:end],bank)))
        # All five motifs represent baseline. Mean distance assesses overall bank
        # agreement; original minimum tolerates alternative normal beat shapes.
        for name,distance in [('nearest',distances.min(axis=0)),
                              ('mean_five',distances.mean(axis=0))]:
            aligned = np.full(end-origin, np.nan)
            aligned[:len(distance)] = distance/np.sqrt(m)
            smooth = pd.Series(aligned).rolling(3*FS,min_periods=1).mean().to_numpy()
            for row in group.itertuples():
                rows.loc[row.Index,name] = np.nanmean(smooth[int(row.Start-origin):int(row.End-origin)])
    np.testing.assert_allclose(rows.nearest,rows.MP_Score,atol=1e-8,rtol=0)
    return rows

def bank_metrics(rows):
    cal = rows[rows.Split.eq('calibration')]
    test = rows[rows.Split.eq('test')]
    out = []
    for name,mp_cols in [('nearest',['nearest']),('mean_five',['mean_five']),
                         ('nearest_plus_mean',['nearest','mean_five'])]:
        for with_hrv in [False,True]:
            cols = mp_cols + (['Delta_HR','Delta_logRMSSD'] if with_hrv else [])
            model = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=42))
            model.fit(cal[cols],cal.Label)
            score = model.predict_proba(test[cols])[:,1]
            out.append({'Subject':rows.Subject.iloc[0],'bank_rule':name,
                        'with_HRV':with_hrv,'test_windows':len(test),
                        'F1':f1_score(test.Label,score>=0.5),
                        'AUROC':roc_auc_score(test.Label,score)})
    return out

def fluss_stress_and_baseline(subject,timeline,flank=120,excl_factor=5):
    import stumpy
    from stumpy import config
    config.STUMPY_THREADS_PER_BLOCK = 64
    ecg = np.load(DATA/'processed_ecg'/f'{subject}_ecg.npy',mmap_mode='r')
    tasks = timeline[timeline.Subject.eq(subject)].set_index('Condition')
    stress = tasks.loc['Stress']
    baseline = tasks.loc['Baseline']
    centers = [('stress_onset', float(stress.Start_Min)*60),
               ('baseline_interior', float(baseline.Start_Min + baseline.Duration_Min/2)*60)]
    rows,curves = [],[]
    for kind,center_seconds in centers:
        center_sample=int(round(center_seconds*FS))
        a,b=center_sample-flank*FS,center_sample+flank*FS
        assert 0<=a<b<=len(ecg)
        wave=resample_poly(np.asarray(ecg[a:b],dtype=float),1,20)
        m=int(1.5*35)
        mp=stumpy.stump(wave,m)
        cac,locations=stumpy.fluss(mp[:,1].astype(np.int64),m,n_regimes=2,excl_factor=excl_factor)
        center=len(wave)//2
        found=int(locations[0])
        assert np.isfinite(cac[found])
        rows.append({'Subject':subject,'window':kind,'center_min':center_seconds/60,
                     'offset_seconds':(found-center)/35,
                     'abs_error_seconds':abs(found-center)/35,
                     'within_30_seconds':abs(found-center)<=30*35,
                     'cac_at_candidate':float(cac[found]),
                     'cac_at_center':float(cac[center])})
        curves.append(pd.DataFrame({'Subject':subject,'window':kind,
                                    'relative_seconds':(np.arange(len(cac))-center)/35,
                                    'CAC':cac}))
    return rows,curves

def main():
    source=pd.read_csv(DATA/'mp_hrv_combined_features.csv')
    timeline=pd.read_csv(DATA/'condition_timeline.csv')
    all_features=[];all_metrics=[];all_boundaries=[];all_curves=[]
    for subject in SUBJECTS:
        rows=bank_scores(subject,source)
        all_features.append(rows)
        all_metrics+=bank_metrics(rows)
        print('bank',subject,flush=True)
    pd.concat(all_features,ignore_index=True).to_csv(OUT/'bank_features.csv',index=False)
    metric_frame=pd.DataFrame(all_metrics)
    metric_frame.to_csv(OUT/'bank_metrics.csv',index=False)
    for subject in SUBJECTS:
        rows,curves=fluss_stress_and_baseline(subject,timeline)
        all_boundaries+=rows;all_curves+=curves
        print('FLUSS',subject,flush=True)
    boundary_frame=pd.DataFrame(all_boundaries)
    boundary_frame.to_csv(OUT/'fluss_stress_vs_baseline.csv',index=False)
    pd.concat(all_curves,ignore_index=True).to_csv(OUT/'cac_curves.csv',index=False)
    print(metric_frame.groupby(['bank_rule','with_HRV'])[['F1','AUROC']].mean())
    print(boundary_frame.groupby('window')[['abs_error_seconds','within_30_seconds','cac_at_candidate','cac_at_center']].agg(['mean','median']))
    print(boundary_frame[boundary_frame.window.eq('stress_onset')][['Subject','offset_seconds','within_30_seconds']].to_string(index=False))

if __name__=='__main__': main()
