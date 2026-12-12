"""Exploratory FLUSS pilot; labels enter only calibration training and evaluation."""
from pathlib import Path
import numpy as np
import pandas as pd
import stumpy
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[1]
OUT = BASE/'work/fluss_pilot'
OUT.mkdir(exist_ok=True)
FS = 700
RATE = 10  # antialiased; exploratory; loses ECG fine structure
WINDOW_SECONDS = 240
STEP_SECONDS = 60
SUBJECTS = ['S2','S3','S9']
timeline = pd.read_csv(BASE/'data/condition_timeline.csv')
windows = pd.read_csv(BASE/'data/windows.csv')
feature_rows = []
boundary_rows = []

for subject in SUBJECTS:
    tasks = timeline[timeline.Subject.eq(subject)].set_index('Condition')
    baseline_start = float(tasks.loc['Baseline','Start_Min'])*60
    stress_start = float(tasks.loc['Stress','Start_Min'])*60
    stress_end = float(tasks.loc['Stress','End_Min'])*60
    amusement_start = tasks.loc['Amusement','Start_Min']
    assert not np.any(amusement_start < stress_start/60)
    ecg = np.load(BASE/'data/processed_ecg'/f'{subject}_ecg.npy',mmap_mode='r')
    peaks = np.load(BASE/'data/rpeaks'/f'{subject}_peaks.npy')
    # Continuous signal: no removal of the interval between baseline and stress.
    a = int(round(baseline_start*FS))
    b = int(round(stress_end*FS))
    wave = resample_poly(np.asarray(ecg[a:b],dtype=np.float64),1,FS//RATE)
    centers = np.arange(WINDOW_SECONDS//2*RATE,len(wave)-WINDOW_SECONDS//2*RATE+1,STEP_SECONDS*RATE)
    candidates = []
    for number,center in enumerate(centers):
        excerpt=wave[center-WINDOW_SECONDS//2*RATE:center+WINDOW_SECONDS//2*RATE]
        mp=stumpy.stump(excerpt,m=15)
        cac,locations=stumpy.fluss(mp[:,1].astype(np.int64),15,n_regimes=2,excl_factor=5)
        location=int(locations[0])
        candidate=(a/FS)+(center-WINDOW_SECONDS//2*RATE+location)/RATE
        candidates.append({'Subject':subject,'grid_center_s':(a/FS)+center/RATE,
                           'candidate_s':candidate,'candidate_cac':float(cac[location]),
                           'cac_center':float(cac[len(excerpt)//2]),
                           'offset_s':(location-len(excerpt)//2)/RATE})
        if number%10==0: print(subject,'processed',number+1,'of',len(centers),'continuous windows',flush=True)
    grid=pd.DataFrame(candidates)
    boundary_rows.extend(candidates)
    # Labels are accessed ONLY here, to select calibration/test rows and to evaluate.
    labeled=windows[windows.subject.eq(subject)].copy()
    for row in labeled.itertuples():
        center=(row.start_sample+row.end_sample)/2/FS
        nearest=grid.iloc[np.abs(grid.grid_center_s-center).argmin()]
        # A full 4-minute context is unavailable at the recording endpoint.
        # Do not attach an old FLUSS result to these last windows.
        if abs(nearest.grid_center_s-center)>STEP_SECONDS/2:
            continue
        start,end=int(row.start_sample),int(row.end_sample)
        beats=peaks[(peaks>=start)&(peaks<end)]
        hr=60/np.mean(np.diff(beats)/FS) if len(beats)>=3 else np.nan
        feature_rows.append({'Subject':subject,'Split':row.split,'Label':row.label,
                             'center_s':center,'grid_center_s':nearest.grid_center_s,
                             'HR':hr,'candidate_cac':nearest.candidate_cac,
                             'cac_center':nearest.cac_center,
                             'abs_offset_s':abs(nearest.offset_s)})

features=pd.DataFrame(feature_rows)
boundaries=pd.DataFrame(boundary_rows)
assert features.HR.notna().all()
features.to_csv(OUT/'features.csv',index=False)
boundaries.to_csv(OUT/'candidate_boundaries.csv',index=False)
models={'HR_only':['HR'],'FLUSS_only':['candidate_cac','cac_center','abs_offset_s'],
        'HR_plus_FLUSS':['HR','candidate_cac','cac_center','abs_offset_s']}
results=[]
for subject, data in features.groupby('Subject'):
    train=data[data.Split.eq('calibration')]
    test=data[data.Split.eq('test')]
    assert len(train)>0 and len(test)>0 and train.Label.nunique()==test.Label.nunique()==2
    for name,cols in models.items():
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=42))
        model.fit(train[cols],train.Label)
        probs=model.predict_proba(test[cols])[:,1]
        results.append({'Subject':subject,'Model':name,'N_test':len(test),
                        'F1':f1_score(test.Label,probs>=0.5),
                        'AUROC':roc_auc_score(test.Label,probs),
                        'Balanced_accuracy':balanced_accuracy_score(test.Label,probs>=0.5)})

results=pd.DataFrame(results)
results.to_csv(OUT/'classification_results.csv',index=False)
print('\nCLASSIFICATION (calibration-trained, later 30s windows):')
print(results.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('\nMEANS:')
print(results.groupby('Model')[['F1','AUROC','Balanced_accuracy']].mean().round(4).to_string())
print('\nBOUNDARIES near known stress start (labels used only here):')
for subject in SUBJECTS:
    start=float(timeline[(timeline.Subject.eq(subject)) & (timeline.Condition.eq('Stress'))].Start_Min.iloc[0])*60
    d=boundaries[(boundaries.Subject.eq(subject)) & (boundaries.grid_center_s.between(start-120,start+120))].copy()
    d['error_s']=abs(d.candidate_s-start)
    best=d.sort_values('error_s').iloc[0]
    print(subject,'nearest candidate:',round(float(best.candidate_s-start),1),'seconds;',
          'CAC:',round(float(best.candidate_cac),3),'; windows examined:',len(d))

# A provisional reject rule from the first eight minutes of baseline only.
# The 4-5 available reference windows make this an unstable exploratory cutoff.
accepted=[]
for subject, group in boundaries.groupby('Subject'):
    task=timeline[timeline.Subject.eq(subject)].set_index('Condition')
    start=float(task.loc['Baseline','Start_Min'])*60
    end=float(task.loc['Baseline','End_Min'])*60
    onset=float(task.loc['Stress','Start_Min'])*60
    reference=group[group.grid_center_s.between(start+120,start+8*60-120)]
    cutoff=np.quantile(reference.candidate_cac,.1)
    proposed=group[group.candidate_cac<cutoff].sort_values('candidate_s').copy()
    proposed['cluster']=(proposed.candidate_s.diff().fillna(999)>30).cumsum()
    unique=proposed.loc[proposed.groupby('cluster').candidate_cac.idxmin()].copy()
    unique['threshold']=cutoff
    unique['baseline_reference_centers']=len(reference)
    unique['in_baseline']=unique.candidate_s.between(start,end)
    unique['within_30s_stress_start']=(unique.candidate_s-onset).abs()<=30
    accepted.append(unique.drop(columns='cluster'))
events=pd.concat(accepted,ignore_index=True)
events.to_csv(OUT/'thresholded_events.csv',index=False)
print('\nTHRESHOLDED EVENTS (stress-onset labels used after prediction only):')
print(events.groupby('Subject')[['in_baseline','within_30s_stress_start']].agg(['size','sum']).to_string())
