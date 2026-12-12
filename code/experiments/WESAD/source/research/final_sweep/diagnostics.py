from pathlib import Path
import numpy as np,pandas as pd
from itertools import product
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon
from search import O,R,metrics,MET,MP,H
from derive import stats
def probability(cal,test,cols):
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(cal[cols],cal.Label).predict_proba(test[cols])[:,1]
def study_quality(d):
    rows=[]
    for sub,g in d.groupby('Subject'):
        cal=g[g.Split=='calibration'];test=g[g.Split=='test'];p=probability(cal,test,MP+H);h=probability(cal,test,H)
        for col in ['spectral','timing','pass55','pass66','pass80']:
            for minimum in [1/3,2/3,1.]:
                ok=test[col].to_numpy()>=minimum-1e-8; y=test.Label.to_numpy()
                for policy in ['abstain','fallback_HRV']:
                    mask=ok if policy=='abstain' else np.ones(len(y),bool)
                    scores=p if policy=='abstain' else np.where(ok,p,h)
                    vals=metrics(y[mask],scores[mask],.5) if len(np.unique(y[mask]))==2 else (np.nan,)*len(MET)
                    rows.append((sub,col,minimum,policy,ok.sum(),len(y),ok[y==1].sum(),(y==1).sum(),*vals))
    z=pd.DataFrame(rows,columns=['Subject','Gate','Minimum','Policy','Pass','All','Pass_stress','All_stress']+MET);z.to_csv(O/'quality_decisions.csv',index=False)
    q=pd.read_csv(R/'results/quality_windows.csv');z=[]
    for cor in [.55,.66,.8]:
        for name in ['spectral','timing','template','spectral_and_template']:
            keep=q.spectral_pass if name=='spectral' else q.timing_pass if name=='timing' else q.timing_pass&(q.template_correlation>=cor)
            if name=='spectral_and_template':keep=keep&q.spectral_pass
            for noise in ['bw_0dB','em_0dB','ma_0dB']:
                for sub,g in q[q.condition.isin(['Clean',noise])].groupby('subject'):
                    y=g.condition.ne('Clean').to_numpy();bad=(~keep.loc[g.index]).astype(float).to_numpy()
                    z.append((sub,name,cor,noise,1-bad[~y].mean(),bad[y].mean(),*metrics(y,bad,.5)))
    pd.DataFrame(z,columns=['Subject','Gate','Correlation','Noise','Clean_retained','Noise_rejected']+MET).to_csv(O/'quality_noise_detection.csv',index=False)
def med(d):
    timing=pd.read_csv(R/'data/condition_timeline.csv');qs=pd.read_csv(R/'results/self_report_by_condition.csv');out=[]
    for s,g in d.groupby('Subject'):
        cal=g[g.Split=='calibration'];test=g[g.Split=='test'];time=timing[timing.Subject.eq(s)];firstmed=time[time.Condition.eq('Meditation')].iloc[0]
        q=qs[qs.Subject.eq(s)].set_index('condition');firstq=q.loc['Medi 1'];row=dict(Subject=s,before_stress=firstmed.Start_Min<time[time.Condition.eq('Stress')].Start_Min.iloc[0],test_before_reference_end=(test.Start<g.med_ref_start.iloc[0]+210000).sum(),test_total=len(test),relaxed_baseline=q.loc['Base','relaxed'],relaxed_meditation=firstq.relaxed)
        for name,c in [('baseline',MP+H),('meditation',['med']+H),('both',MP+['med']+H)]:
            row.update({name+'_'+m:v for m,v in zip(MET,metrics(test.Label.to_numpy(),probability(cal,test,c),.5))})
        out.append(row)
    pd.DataFrame(out).to_csv(O/'meditation_matched.csv',index=False)
def events():
    grid=pd.read_csv(R/'work/fluss_native700/all_candidates.csv');timeline=pd.read_csv(R/'data/condition_timeline.csv');rows=[];candidate=[]
    for sub,g in grid.groupby('Subject'):
        task=timeline[timeline.Subject.eq(sub)].set_index('Condition');b=task.loc['Baseline','Start_Min']*60;e=task.loc['Baseline','End_Min']*60;s=task.loc['Stress','Start_Min']*60
        p=np.load(R/'data/rpeaks'/f'{sub}_peaks.npy');ecg=np.load(R/'data/processed_ecg'/f'{sub}_ecg.npy',mmap_mode='r')
        g=g.copy()
        for i,r in g.iterrows():
            k=round(r.candidate_s*700);a=k-10500;v=k+10500
            for var,left,right in [('pre',a,k),('post',k,v)]:
                rr=np.diff(p[(p>=left)&(p<right)]);g.loc[i,var]=42000/np.median(rr) if len(rr) else np.nan
            q=stats(ecg[a:v],p[(p>=a)&(p<v)]-a);g.loc[i,'quality66']=q['pass66'];g.loc[i,'spectral']=q['spectral']
        candidate.append(g)
        ref=g[(g.window_start_s>=b-0.01)&(g.window_start_s+60<=b+480+.01)]
        for quant,delta,gate in product([.05,.1,.25,.5],[None,0,3,6],['none','spectral','template66']):
            keep=g.candidate_cac<ref.candidate_cac.quantile(quant)
            if delta is not None:keep &=g.post-g.pre>=delta
            if gate=='spectral':keep &=g.spectral==1
            if gate=='template66':keep &=g.quality66>=2/3
            d=g[keep&(g.candidate_s>=b+480)].sort_values('candidate_s').copy()
            if len(d):
                clusters=(d.candidate_s.diff().fillna(99)>15).cumsum();d=d.loc[d.groupby(clusters).candidate_cac.idxmin()]
            hit=d[(d.candidate_s-s).abs()<=30]
            rows.append((sub,quant,str(delta),gate,len(d),len(hit)>0,(d.candidate_s<e).sum(),((d.candidate_s>=e)&(d.candidate_s<s-30)).sum(),(e-b-480)/3600,min(abs(hit.candidate_s-s)) if len(hit) else np.nan))
    pd.concat(candidate).to_csv(O/'event_candidates.csv',index=False)
    z=pd.DataFrame(rows,columns=['Subject','Quantile','Min_HR_rise','Gate','Alerts','Hit','Baseline_alerts','Earlier_gap_alerts','Baseline_hours','Hit_error_s'])
    z.to_csv(O/'event_sweep.csv',index=False)
    a=z.groupby(['Quantile','Min_HR_rise','Gate'])[['Alerts','Hit','Baseline_alerts','Earlier_gap_alerts','Baseline_hours']].sum().reset_index();a['event_precision_all_alerts']=a.Hit/a.Alerts;a['event_recall']=a.Hit/7;a['event_F1']=2*a.Hit/(7+a.Alerts);a['baseline_alerts_per_hour']=a.Baseline_alerts/a.Baseline_hours;a.to_csv(O/'event_summary.csv',index=False)
if __name__=='__main__':
    import search
    d=search.join(False);study_quality(d);med(d);events()
