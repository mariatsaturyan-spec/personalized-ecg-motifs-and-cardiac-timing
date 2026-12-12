"""Run from project root, or from the extracted package with joined inputs."""
import sys,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
O=Path(__file__).resolve().parent; R=Path('research'); key=['Subject','Start']
H=['Delta_HR','Delta_logRMSSD'];MP=['MP_Score']
def join(native_ready=True):
    d=pd.read_csv(R/'results/window_features.csv')
    for f,cols in [(R/'results/mean_motif_template/features.csv',['mean_waveform']),(R/'results/mp_stress_revision/bank_features.csv',['mean_five'])]:
        d=d.merge(pd.read_csv(f)[key+cols],on=key,validate='1:1')
    d=d.merge(pd.read_csv(O/'derived.csv'),on=key,validate='1:1')
    if not native_ready: return d
    native=pd.concat([pd.read_csv(p) for p in sorted(O.glob('native_S*.csv'))]);assert len(native)==490
    d=d.merge(native,on=key,how='left',validate='1:1')
    g=pd.read_csv(R/'work/fluss_native700/aligned_features.csv');g['Start']=np.rint(g.window_center_s*700-10500).astype(int)
    d=d.merge(g[key+['candidate_cac','cac_center','abs_offset_s']],on=key,how='left',validate='1:1')
    assert len(d)==1057 and d.Subject.nunique()==15;d.to_csv(O/'analysis_inputs.csv',index=False)
    return d
def designs(d,scope):
    out={'HR':H[:1],'HRV':H,'Original MP':MP,'Original MP + HRV':MP+H}
    for k,cols in [('Mean waveform',['mean_waveform']),('Mean distances',['mean_five']),('Nearest + mean distances',MP+['mean_five']),('Nearest + mean waveform',MP+['mean_waveform']),('Two means + nearest',MP+['mean_waveform','mean_five'])]:
        out[k]=cols;out[k+' + HRV']=cols+H
    for col in [c for c in d if c.startswith(('adaptive_','fixed_'))]:
        out[col]=[col];out[col+' + HRV']=[col]+H
    for k,cols in [('Spectral SQI',['ps','bs','kurt']),('Orphanidou-style SQI',['timing','corr','pass66']),('Both quality measures',['ps','bs','kurt','timing','corr','pass66'])]:
        out[k]=cols;out[k+' + MP + HRV']=MP+H+cols
    out['Meditation MP']=['med'];out['Meditation MP + HRV']=['med']+H;out['Baseline + meditation MP + HRV']=MP+['med']+H
    if scope!='All15':
        for m in [525,1050]:
            prefix=f'f{m}_';geom=[prefix+x for x in ['depth','center','offset']]
            for desc,cols in [('geometry',geom),('direction',geom+[prefix+'hrjump'])]:
                for suffix,base in [('',[]),(' + HRV',H),(' + MP + HRV',H+MP),(' + MP + HRV + quality',H+MP+['corr','timing','ps'])]:
                    out[f'FLUSS 30s m{m} {desc}'+suffix]=base+cols
        if scope=='Seven261':
            for suffix,base in [('',[]),(' + HRV',H),(' + MP + HRV',H+MP)]:
                out['FLUSS 60s'+suffix]=base+['candidate_cac','cac_center','abs_offset_s']
    return out
def rules():
    for c in [.1,1,10]: yield f'LR C={c}',LogisticRegression(C=c,max_iter=1000)
    for c,g in [(1,.1),(1,'scale'),(10,'scale')]:yield f'RBF-SVM C={c} gamma={g}',SVC(C=c,gamma=g)
    yield 'Tree depth=2',DecisionTreeClassifier(max_depth=2,min_samples_leaf=2,random_state=42)
def metrics(y,s,t):
    pred=s>=t;one=y==1;tp=(pred&one).sum();fp=(pred&~one).sum();fn=(~pred&one).sum();tn=(~pred&~one).sum();den=np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
    return (2*tp/max(1,2*tp+fp+fn),(rankdata(s)[one].sum()-one.sum()*(one.sum()+1)/2)/(one.sum()*(~one).sum()),(tp/one.sum()+tn/(~one).sum())/2,(tp*tn-fp*fn)/den if den else 0,tp/max(1,tp+fp),tp/one.sum(),tn/(~one).sum())
MET=['F1','AUROC','BA','MCC','Precision','Recall','Specificity']
def evaluate(scope,d,feature_sets=None):
    rows=[]
    for sub,g in d.groupby('Subject'):
        g=g.sort_values('Start');cal=g.Split.eq('calibration').to_numpy();test=~cal;y=g.Label.to_numpy();ord=g.groupby(['Split','Label']).cumcount().to_numpy()
        assert cal.sum()==32
        splits=[('validation',cal&(ord<5),cal&(ord>=11)),('test',cal,test)]
        for name,cols in (feature_sets or designs(d,scope)).items():
            x=g[cols].to_numpy();assert np.isfinite(x).all()
            for split,train,ev in splits:
                scale=StandardScaler().fit(x[train]);xt=scale.transform(x[train]);xe=scale.transform(x[ev])
                for alg,model in rules():
                    model.fit(xt,y[train]);score=(expit(model.decision_function(xe)) if isinstance(model,SVC) else model.predict_proba(xe)[:,1])
                    for t in [.3,.4,.5,.6,.7]:
                        rows.append((scope,sub,name,alg,t,split,*metrics(y[ev],score,t)))
        print(scope,sub,flush=True)
    return pd.DataFrame(rows,columns=['Scope','Subject','Features','Classifier','Cutoff','Split']+MET)
def winners(z):
    k=['Scope','Features','Classifier','Cutoff'];a=z.groupby(k+['Split'])[MET].mean().unstack();a.columns=[s+'_'+m for m,s in a];a=a.reset_index();a.to_csv(O/'grid_means.csv',index=False)
    out=[]
    for mode in ['validation','test']:
        rank=a.sort_values([mode+'_'+m for m in ['F1','BA','AUROC']]+['Classifier','Cutoff'],ascending=[False,False,False,True,True])
        win=rank.drop_duplicates(['Scope','Features']).copy();win['Selected_by']=mode;out.append(win)
    pd.concat(out).to_csv(O/'best_by_feature_set.csv',index=False)
if __name__=='__main__':
    d=pd.read_csv(O/'analysis_inputs.csv') if (O/'analysis_inputs.csv').exists() else join()
    scopes={'All15':d,'Seven266':d[d.f525_depth.notna()],'Seven261':d[d.candidate_cac.notna()]}
    tables=[]
    for s,g in scopes.items():
        path=O/f'{s}_grid.csv.gz'
        if not path.exists(): evaluate(s,g).to_csv(path,index=False)
        tables.append(pd.read_csv(path))
    z=pd.concat(tables,ignore_index=True)
    z.to_csv(O/'participant_grid.csv.gz',index=False);winners(z)
