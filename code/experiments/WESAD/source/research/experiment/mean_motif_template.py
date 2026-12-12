"""Literal average of five saved motif waveforms; exploratory WESAD comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,roc_auc_score
from features import profiles

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
OUT=ROOT/'results/mean_motif_template'
OUT.mkdir(parents=True,exist_ok=True)
FS=700

def run_subject(subject,source):
    rows=source[source.Subject.eq(subject)].copy()
    with np.load(DATA/'zhanna_comparisons/v3_fair_30second'/f'{subject}_motifs.npz') as data:
        motifs=data['motifs']
    # This is the user's intended literal samplewise mean, without beat alignment.
    template=motifs.mean(axis=0,keepdims=True)
    ecg=np.load(DATA/'processed_ecg'/f'{subject}_ecg.npy',mmap_mode='r')
    for _,group in rows.groupby(['Split','Label'],sort=False):
        start,end=int(group.Start.min()),int(group.End.max())
        d=next(profiles(ecg[start:end],template))/np.sqrt(template.shape[1])
        aligned=np.full(end-start,np.nan)
        aligned[:len(d)]=d
        smooth=pd.Series(aligned).rolling(3*FS,min_periods=1).mean().to_numpy()
        for row in group.itertuples():
            rows.loc[row.Index,'mean_waveform']=np.nanmean(smooth[int(row.Start-start):int(row.End-start)])
    results=[]
    cal,test=rows[rows.Split.eq('calibration')],rows[rows.Split.eq('test')]
    for name,cols in [('original_nearest',['MP_Score']),
                      ('averaged_waveform',['mean_waveform']),
                      ('nearest_plus_averaged_waveform',['MP_Score','mean_waveform'])]:
        for hrv in [False,True]:
            use=cols+(['Delta_HR','Delta_logRMSSD'] if hrv else [])
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=42))
            model.fit(cal[use],cal.Label)
            p=model.predict_proba(test[use])[:,1]
            results.append({'Subject':subject,'rule':name,'with_HRV':hrv,
                            'test_windows':len(test),'F1':f1_score(test.Label,p>=.5),
                            'AUROC':roc_auc_score(test.Label,p)})
    return rows,results

if __name__=='__main__':
    source=pd.read_csv(DATA/'mp_hrv_combined_features.csv')
    all_rows=[];all_metrics=[]
    for sub in source.Subject.unique():
        rows,metrics=run_subject(sub,source)
        all_rows.append(rows);all_metrics.extend(metrics)
        print(sub,flush=True)
    pd.concat(all_rows,ignore_index=True).to_csv(OUT/'features.csv',index=False)
    metrics=pd.DataFrame(all_metrics)
    metrics.to_csv(OUT/'metrics.csv',index=False)
    print(metrics.groupby(['rule','with_HRV'])[['F1','AUROC']].agg(['mean','std']).round(4))
