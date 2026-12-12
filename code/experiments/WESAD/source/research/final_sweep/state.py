"""Offline FLUSS segments labeled by calibrated cardiac features on each side."""
from search import *
def run():
    w=pd.read_csv(R/'results/window_features.csv');grid=pd.read_csv(O/'event_candidates.csv');t=pd.read_csv(R/'data/condition_timeline.csv')
    rows=[]
    for s,g in grid.groupby('Subject'):
        tasks=t[t.Subject.eq(s)].set_index('Condition')
        start=tasks.loc['Baseline','Start_Min']*60;end=tasks.loc['Stress','End_Min']*60
        ref=g[g.window_start_s+60<=start+480+.01]
        p=np.load(R/'data/rpeaks'/f'{s}_peaks.npy')/700
        z=w[w.Subject.eq(s)].sort_values('Start');centers=(z.Start+z.End).to_numpy()/1400
        for quant in [.05,.1,.25,.5]:
            for gate in ['none','template']:
                use=g[g.candidate_cac<ref.candidate_cac.quantile(quant)]
                if gate=='template':use=use[use.quality66>=2/3]
                breaks=np.r_[start,np.sort(use.candidate_s),end];interval=np.searchsorted(breaks,centers,side='right')-1
                for mode in ['first30','last30_to_center','whole_segment']:
                    feat=[]
                    for j,c in zip(interval,centers):
                        a,b=breaks[j:j+2]
                        if mode=='first30':b=min(b,a+30)
                        if mode=='last30_to_center':b=c;a=max(a,c-30)
                        q=p[(p>=a)&(p<b)];rr=np.diff(q);feat.append([60/rr.mean(),np.log(np.sqrt(np.mean(np.diff(rr)**2))+.000001)] if len(rr)>=3 else [np.nan,np.nan])
                    X=np.array(feat);cal=z.Split.eq('calibration').to_numpy();test=~cal;y=z.Label.to_numpy()
                    for val,train,ev in [('validation',cal&(z.groupby(['Split','Label']).cumcount().to_numpy()<5),cal&(z.groupby(['Split','Label']).cumcount().to_numpy()>=11)),('test',cal,test)]:
                        # Use calibration-only medians if a segment contains too few beats.
                        med=np.nanmedian(X[train],axis=0);a=np.where(np.isfinite(X),X,med)
                        scaler=StandardScaler().fit(a[train]);model=LogisticRegression().fit(scaler.transform(a[train]),y[train])
                        score=model.predict_proba(scaler.transform(a[ev]))[:,1]
                        for cut in [.35,.5,.65]:
                            rows.append((s,quant,gate,mode,cut,val,*metrics(y[ev],score,cut)))
    z=pd.DataFrame(rows,columns=['Subject','CAC_quantile','Quality','Segment_HRV','Cutoff','Split']+MET);z.to_csv(O/'segment_state_scores.csv',index=False)
if __name__=='__main__':run()
