"""Re-extract motif distances within isolated windows. Apply a fixed classifier to other tasks."""
from search import *
sys.path.insert(0,str(R/'experiment'))
from features import profiles
from diagnostics import probability
from derive import stats
def feature_sets(scope):
    out={'Nearest': ['local_near'], 'Nearest + HRV':['local_near']+H,'Mean waveform + HRV':['local_wave']+H,'Nearest + mean waveform + HRV':['local_near','local_wave']+H,'Nearest + mean distances + HRV':['local_near','local_dist']+H,'Spectral SQI + nearest + HRV':['ps','bs','kurt','local_near']+H}
    if scope=='Seven266':out['FLUSS + nearest + HRV']=['f1050_'+n for n in ['depth','center','offset','hrjump']]+['local_near']+H
    return out
def rawhr(p):
    rr=np.diff(p)/700
    assert len(rr)>=4
    return np.array([60/rr.mean(),np.log(np.sqrt(np.mean(np.diff(rr)**2)))])
def distance_features(x,bank):
    profiles_all=np.stack(list(profiles(x,bank)))
    m=bank.shape[1]
    out=[]
    for d in [profiles_all[:-1].min(0),profiles_all[:-1].mean(0),profiles_all[-1]]:
        padded=np.pad(d,(0,m-1),constant_values=np.nan)
        out.append(pd.Series(padded).rolling(2100,min_periods=1).mean().mean()/np.sqrt(m))
    return out
def extract():
    d=pd.read_csv(O/'analysis_inputs.csv'); t=pd.read_csv(R/'data/condition_timeline.csv')
    ref=pd.read_csv(R/'data/reference.csv').set_index('subject')
    tasks=[]; cols=['local_near','local_dist','local_wave']
    for s,g in d.groupby('Subject'):
        ecg=np.load(R/'data/processed_ecg'/f'{s}_ecg.npy',mmap_mode='r');p=np.load(R/'data/rpeaks'/f'{s}_peaks.npy')
        def peaks(a):return p[np.searchsorted(p,a):np.searchsorted(p,a+21000)]-a
        a=int(ref.loc[s,'start_sample'])
        h=np.stack([rawhr(peaks(k)) for k in range(a,a+210000,21000)]);mu=np.median(h,axis=0);scale=np.maximum(1e-6,1.4826*np.median(np.abs(h-mu),axis=0))
        with np.load(R/'data/zhanna_comparisons/v3_fair_30second'/f'{s}_motifs.npz') as f:bank=f['motifs']
        bank=np.vstack((bank,bank.mean(0)))
        for row in g.itertuples():
            np.testing.assert_allclose((rawhr(peaks(row.Start))-mu)/scale,[row.Delta_HR,row.Delta_logRMSSD],rtol=1e-8,atol=1e-8)
            d.loc[row.Index,cols]=distance_features(ecg[row.Start:row.End],bank)
        blocks=t[t.Subject.eq(s)].sort_values('Start_Min');stress=blocks[blocks.Condition=='Stress'].iloc[0].Start_Min;med=0
        for r in blocks[blocks.Condition.isin(['Meditation','Amusement'])].itertuples():
            if r.Condition=='Meditation':med+=1
            block=r.Condition+(str(med) if r.Condition=='Meditation' else '')
            for a in range(round(r.Start_Min*42000),round(r.End_Min*42000)-21000+1,21000):
                x=ecg[a:a+21000];pp=peaks(a);info=stats(x,pp)
                tasks.append(dict(Subject=s,Block=block,Before_stress=r.End_Min<stress,Start=a,**dict(zip(cols,distance_features(x,bank))),**dict(zip(H,(rawhr(pp)-mu)/scale)),**{c:info[c] for c in ['ps','bs','kurt']}))
    d.to_csv(O/'isolated_inputs.csv',index=False);pd.DataFrame(tasks).to_csv(O/'other_task_inputs.csv',index=False)
def score():
    d=pd.read_csv(O/'isolated_inputs.csv');other=pd.read_csv(O/'other_task_inputs.csv');result=[]
    for scope,ds in [('All15',d),('Seven266',d[d.f525_depth.notna()])]:
        result.append(evaluate(scope,ds,feature_sets(scope)))
    z=pd.concat(result);z.to_csv(O/'isolated_participant.csv.gz',index=False)
    k=['Scope','Features','Classifier','Cutoff'];a=z.groupby(k+['Split'])[MET].mean().unstack();a.columns=[s+'_'+m for m,s in a];a.reset_index().to_csv(O/'isolated_grid.csv',index=False)
    rows=[]
    for s,g in other.groupby('Subject'):
        cal=d[(d.Subject==s)&(d.Split=='calibration')]
        for name,cols in feature_sets('All15').items():
            p=probability(cal,g,cols)
            for row,pr in zip(g.itertuples(),p):rows.append((s,row.Block,row.Before_stress,row.Start,name,pr,pr>=.5))
    a=pd.DataFrame(rows,columns=['Subject','Block','Before_stress','Start','Features','Score','Called_stress']);a.to_csv(O/'other_task_predictions.csv.gz',index=False)
    a.groupby(['Subject','Block','Before_stress','Features']).agg(Windows=('Score','size'),Stress_calls=('Called_stress','sum'),Stress_fraction=('Called_stress','mean')).reset_index().to_csv(O/'other_task_by_person.csv',index=False)
if __name__=='__main__':
    if not (O/'isolated_inputs.csv').exists():extract()
    score()
