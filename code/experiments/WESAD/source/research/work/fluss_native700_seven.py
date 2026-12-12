"""FLUSS on native 700 Hz ECG for every baseline-before-stress WESAD participant.

One 60-second full-rate window per minute keeps the exact STUMPY self-join
tractable on CPU. Labels never enter the FLUSS call or candidate scoring.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import stumpy
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'work/fluss_native700'
OUT.mkdir(exist_ok=True)
FS = 700
CONTEXT_S = 60
STRIDE_S = 60
M = 1050  # 1.5 seconds; same sample duration as original MP
T = pd.read_csv(ROOT/'data/condition_timeline.csv')
SOURCE = pd.read_csv(ROOT/'data/mp_hrv_combined_features.csv')

subjects = []
for subject, group in T.groupby('Subject'):
    tasks = group.set_index('Condition')
    baseline = tasks.loc['Baseline']
    stress = tasks.loc['Stress']
    amuse = tasks.loc['Amusement']
    if baseline.Start_Min < stress.Start_Min and not (baseline.End_Min < amuse.Start_Min < stress.Start_Min):
        subjects.append(subject)
assert set(subjects) == {'S2','S3','S6','S9','S11','S14','S16'}
print('Eligible:',subjects,flush=True)

all_candidates=[]
for subject in subjects:
    target=OUT/f'{subject}_candidates.csv'
    if target.exists():
        rows=pd.read_csv(target)
        print(subject,'using completed full-rate scan',len(rows),flush=True)
        all_candidates.append(rows)
        continue
    tasks=T[T.Subject.eq(subject)].set_index('Condition')
    start=int(round(float(tasks.loc['Baseline','Start_Min'])*60*FS))
    end=int(round(float(tasks.loc['Stress','End_Min'])*60*FS))
    ecg=np.load(ROOT/'data/processed_ecg'/f'{subject}_ecg.npy',mmap_mode='r')
    assert 0<=start<end<=len(ecg)
    width=CONTEXT_S*FS
    step=STRIDE_S*FS
    checkpoint=OUT/f'{subject}_partial.csv'
    rows=pd.read_csv(checkpoint).to_dict('records') if checkpoint.exists() else []
    for i,left in enumerate(range(start,end-width+1,step)):
        if i<len(rows):
            continue
        wave=np.asarray(ecg[left:left+width],dtype=np.float64)
        mp=stumpy.stump(wave,m=M)
        cac,locations=stumpy.fluss(mp[:,1].astype(np.int64),M,n_regimes=2,excl_factor=5)
        pos=int(locations[0])
        if not np.isfinite(cac[pos]):
            raise ValueError((subject,i,'nonfinite candidate'))
        rows.append({'Subject':subject,'window_start_s':left/FS,
                     'window_center_s':(left+width/2)/FS,
                     'candidate_s':(left+pos)/FS,
                     'candidate_cac':float(cac[pos]),
                     'cac_center':float(cac[len(cac)//2]),
                     'offset_s':(pos-len(cac)//2)/FS})
        if (i+1)%10==0:
            # Save checkpoints and resume without repeating all prior windows.
            pd.DataFrame(rows).to_csv(checkpoint,index=False)
            print(subject,i+1,'native 700-Hz windows',flush=True)
    result=pd.DataFrame(rows)
    result.to_csv(target,index=False)
    checkpoint.unlink(missing_ok=True)
    all_candidates.append(result)

grid=pd.concat(all_candidates,ignore_index=True)
grid.to_csv(OUT/'all_candidates.csv',index=False)
features=[]
for subject in subjects:
    d=grid[grid.Subject.eq(subject)]
    for row in SOURCE[SOURCE.Subject.eq(subject)].itertuples():
        center=(row.Start+row.End)/(2*FS)
        nearest=d.iloc[np.abs(d.window_center_s-center).argmin()]
        if abs(nearest.window_center_s-center)>STRIDE_S/2:
            continue
        # Keep the original 16 + 16 calibration windows. A context near a
        # split may contain unlabeled future ECG, but no future labels.
        features.append({'Subject':subject,'Split':row.Split,'Label':row.Label,
                         'window_center_s':center,
                         'Delta_HR':row.Delta_HR,'Delta_logRMSSD':row.Delta_logRMSSD,
                         'MP_Score':row.MP_Score,
                         'candidate_cac':nearest.candidate_cac,
                         'cac_center':nearest.cac_center,
                         'abs_offset_s':abs(nearest.offset_s)})
features=pd.DataFrame(features)
features.to_csv(OUT/'aligned_features.csv',index=False)
models={'HRV':['Delta_HR','Delta_logRMSSD'],
        'MP+HRV':['MP_Score','Delta_HR','Delta_logRMSSD'],
        'FLUSS+HRV':['candidate_cac','cac_center','abs_offset_s','Delta_HR','Delta_logRMSSD'],
        'MP+FLUSS+HRV':['MP_Score','candidate_cac','cac_center','abs_offset_s','Delta_HR','Delta_logRMSSD']}
scores=[]
for subject, d in features.groupby('Subject'):
    cal=d[d.Split.eq('calibration')]
    test=d[d.Split.eq('test')]
    assert cal.Label.nunique()==test.Label.nunique()==2,subject
    for name,columns in models.items():
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=42))
        model.fit(cal[columns],cal.Label)
        prob=model.predict_proba(test[columns])[:,1]
        scores.append({'Subject':subject,'Model':name,'test_windows':len(test),
                       'F1':f1_score(test.Label,prob>=.5),
                       'AUROC':roc_auc_score(test.Label,prob),
                       'Balanced_accuracy':balanced_accuracy_score(test.Label,prob>=.5)})
results=pd.DataFrame(scores)
results.to_csv(OUT/'classification.csv',index=False)
print('\nCLASSIFICATION:',flush=True)
print(results.to_string(index=False),flush=True)
print('\nMEANS:',flush=True)
print(results.groupby('Model')[['F1','AUROC','Balanced_accuracy']].mean().round(4).to_string(),flush=True)

events=[]
for subject, d in grid.groupby('Subject'):
    tasks=T[T.Subject.eq(subject)].set_index('Condition')
    baseline_start=float(tasks.loc['Baseline','Start_Min'])*60
    baseline_end=float(tasks.loc['Baseline','End_Min'])*60
    stress_start=float(tasks.loc['Stress','Start_Min'])*60
    reference=d[d.window_center_s.between(baseline_start+30,baseline_start+8*60-30)]
    assert len(reference)>=6,subject
    cutoff=float(reference.candidate_cac.quantile(.1))
    eligible=d[d.candidate_cac<cutoff].sort_values('candidate_s').copy()
    eligible['group']=(eligible.candidate_s.diff().fillna(1000)>15).cumsum()
    if eligible.empty:
        continue
    kept=eligible.loc[eligible.groupby('group').candidate_cac.idxmin()].drop(columns='group')
    kept['cutoff']=cutoff
    kept['in_baseline']=kept.candidate_s.between(baseline_start,baseline_end)
    kept['within_30s_stress_start']=(kept.candidate_s-stress_start).abs()<=30
    events.append(kept)
if events:
    events=pd.concat(events,ignore_index=True)
    events.to_csv(OUT/'accepted_events.csv',index=False)
    print('\nEVENTS:',flush=True)
    print(events.groupby('Subject')[['in_baseline','within_30s_stress_start']].agg(['size','sum']).to_string(),flush=True)
