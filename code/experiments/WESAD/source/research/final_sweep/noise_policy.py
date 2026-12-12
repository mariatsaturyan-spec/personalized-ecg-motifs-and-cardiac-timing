"""Reference-only corruption. Gate a frozen classifier using observed reference quality."""
from search import *
from diagnostics import probability
def run():
    f=pd.read_csv(R/'results/window_features.csv');q=pd.read_csv(R/'results/quality_windows.csv');noisy=pd.read_csv(R/'results/quality_predictions.csv');rows=[]
    for s,g in f.groupby('Subject'):
        cal=g[g.Split=='calibration'];test=g[g.Split=='test'].sort_values('Start');h=probability(cal,test,H);clean=probability(cal,test,MP+H)
        for cond,region in q[q.subject.eq(s)].groupby('condition'):
            keycond=cond.lower()
            for motif in ['ungated','spectral','timing','full','full_both']:
                if keycond=='clean' and motif!='ungated':continue
                raw=noisy[(noisy.Subject==s)&(noisy.Condition==cond)&(noisy.Method==motif)].sort_values('Start')
                if keycond=='clean':score=clean
                elif len(raw)==0:score=None
                else:
                    np.testing.assert_array_equal(raw.Start,test.Start)
                    score=raw.Score.to_numpy()
                for gate,frac in [('spectral',region.spectral_pass.mean()),('timing',region.timing_pass.mean()),('orphanidou',region.full_pass.mean()),('combined',(region.spectral_pass&region.full_pass).mean())]:
                    for thresh in [0,.1,.25,.5,.75,.9,1]:
                        use_hrv=score is None or frac<thresh
                        vals=metrics(test.Label.to_numpy(),h if use_hrv else score,.5)
                        rows.append((s,cond,motif,gate,thresh,frac,use_hrv,*vals))
    z=pd.DataFrame(rows,columns=['Subject','Condition','Motif_gate','Quality_rule','Minimum_pass','Pass_fraction','Used_HRV']+MET)
    z.to_csv(O/'noise_fallback_participant.csv',index=False)
    a=z.groupby(['Condition','Motif_gate','Quality_rule','Minimum_pass'])[['Used_HRV']+MET].mean().reset_index();a.to_csv(O/'noise_fallback_sweep.csv',index=False)
    # Test a frozen rule, and choose gate + fallback cutoffs without the held participant's outcomes.
    sub=z[z.Condition!='Clean'].copy();k=['Motif_gate','Quality_rule','Minimum_pass']
    selected=[]
    for person in sorted(sub.Subject.unique()):
        a=sub[sub.Subject!=person].groupby(k)[MET].mean().sort_values(['F1','BA','AUROC'],ascending=False)
        key=a.index[0];hold=sub[sub.Subject==person]
        for col,v in zip(k,key):hold=hold[hold[col]==v]
        selected.append(hold)
    pd.concat(selected).to_csv(O/'noise_fallback_held_person.csv',index=False)
if __name__=='__main__':run()
