"""Compare FLUSS boundaries with uniform blocks at matched segment count, and local HRV.
Leave one participant out of classifier fitting. Test annotations only score predictions."""
from search import *
from diagnostics import probability
def cardiac(p,a,b):
    rr=np.diff(p[(p>=a)&(p<b)])
    return [60/rr.mean(),np.log(np.sqrt(np.mean(np.diff(rr)**2))+1e-6)] if len(rr)>=3 else [np.nan,np.nan]
def run():
    g=pd.read_csv(O/'event_candidates.csv');w=pd.read_csv(R/'results/window_features.csv');t=pd.read_csv(R/'data/condition_timeline.csv');rows=[]
    for s,scan in g.groupby('Subject'):
        task=t[t.Subject.eq(s)].set_index('Condition');a=task.loc['Baseline','Start_Min']*60;b=task.loc['Stress','End_Min']*60
        p=np.load(R/'data/rpeaks'/f'{s}_peaks.npy')/700;ref=np.array([cardiac(p,a+i,a+i+30) for i in range(0,300,30)]);mu=np.nanmedian(ref,axis=0);scale=np.maximum(np.nanmedian(np.abs(ref-mu),axis=0),[1,.05])
        d=w[w.Subject.eq(s)].copy();times=(d.Start+d.End).to_numpy()/1400;refscan=scan[scan.window_start_s+60<=a+480+.01]
        for q in [.05,.10,.25,.50]:
            breaks=np.r_[a,np.sort(scan.loc[scan.candidate_cac<refscan.candidate_cac.quantile(q),'candidate_s']),b]
            for method in ['FLUSS','uniform','local30','shift180']:
                if method=='uniform':k=np.linspace(a,b,len(breaks))
                elif method=='shift180':k=np.r_[a,np.sort(a+(breaks[1:-1]-a+180)%(b-a)),b]
                else:k=breaks
                sides=np.searchsorted(k,times,side='right')-1;features=[]
                for j,center in zip(sides,times):
                    left,right=(center-15,center+15) if method=='local30' else (k[j],k[j+1])
                    features.append(cardiac(p,left,right))
                x=(np.where(np.isfinite(features),features,mu)-mu)/scale
                for i,r in enumerate(d.itertuples()):
                    rows.append((s,r.Split,r.Label,r.Start,method,q,*x[i],sides[i],k[sides[i]+1]-k[sides[i]]))
    v=pd.DataFrame(rows,columns=['Subject','Split','Label','Start','Segmentation','Quantile','HR','logRMSSD','segment','duration'])
    out=[]
    for (method,q),table in v.groupby(['Segmentation','Quantile']):
        for s in table.Subject.unique():
            cal=table[(table.Subject!=s)&(table.Split=='calibration')];test=table[(table.Subject==s)&(table.Split=='test')]
            probs=probability(cal,test,['HR','logRMSSD']);out.append((s,method,q,*metrics(test.Label.to_numpy(),probs,.5)))
    pd.DataFrame(out,columns=['Subject','Segmentation','Quantile']+MET).to_csv(O/'segment_held_person.csv',index=False)
    v.to_csv(O/'segment_control_inputs.csv.gz',index=False)
if __name__=='__main__':run()
