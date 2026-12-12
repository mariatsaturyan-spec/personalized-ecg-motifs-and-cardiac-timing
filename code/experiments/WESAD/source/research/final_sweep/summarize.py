from search import *
from scipy.stats import wilcoxon
from sklearn.metrics import confusion_matrix
def run():
    z=pd.read_csv(O/'participant_grid.csv.gz');a=pd.read_csv(O/'grid_means.csv')
    keys=['Features','Classifier','Cutoff'];disjoint=[]
    def select(a,mode):
        return a.sort_values([mode+'_F1',mode+'_BA',mode+'_AUROC','Classifier','Cutoff'],ascending=[False,False,False,True,True]).iloc[0]
    board=[]
    for scope,d in a.groupby('Scope'):
        name=d.Features
        groups={'HRV':name.eq('HRV'),'MP alone':name.isin(['Original MP','Mean waveform','Mean distances','Nearest + mean distances','Nearest + mean waveform','Two means + nearest'])|((name.str.startswith(('fixed_','adaptive_')))&~name.str.contains('HRV')),'Original MP + HRV':name.eq('Original MP + HRV'),'Motif variants + HRV':name.str.endswith('HRV')&~name.str.contains('quality|SQI|FLUSS|Meditation|meditation',case=False)&~name.isin(['HRV','Original MP + HRV']),'Quality + MP + HRV':name.str.contains('SQI|quality measures',case=False)&name.str.endswith('HRV'),'Meditation reference':name.str.contains('meditation',case=False),'FLUSS alone':name.str.startswith('FLUSS')&~name.str.contains('HRV'),'FLUSS + HRV':name.str.startswith('FLUSS')&name.str.endswith('HRV')&~name.str.contains('MP'),'FLUSS + MP + HRV':name.str.startswith('FLUSS')&name.str.contains('MP')}
        for family,mask in groups.items():
            if not mask.any():continue
            for mode in ['validation','test']:
                r=select(d[mask],mode).to_dict();r.update(Family=family,Selected_by=mode);board.append(r)
    pd.DataFrame(board).to_csv(O/'family_winners.csv',index=False)
    per=[]
    for mode in ['validation','test']:
        for obj in ['F1','AUROC','BA','MCC']:
            for unit in ['Features','Classifier']:
                r=a.sort_values([mode+'_'+obj,mode+'_F1'],ascending=False).drop_duplicates(['Scope',unit]);r=r.copy();r['Selected_by']=mode;r['Objective']=obj;r['Unit']=unit;per.append(r)
    pd.concat(per).to_csv(O/'winners_by_objective.csv',index=False)
    rng=np.random.default_rng(42);rows=[]
    for sc,feat in [('All15','Meditation MP + HRV'),('All15','Nearest + mean distances + HRV'),('All15','Orphanidou-style SQI + MP + HRV'),('Seven266','FLUSS 30s m1050 geometry + MP + HRV'),('Seven261','FLUSS 60s + MP + HRV')]:
        fixed=z[(z.Split=='test')&(z.Scope==sc)&(z.Classifier=='LR C=1')&(z.Cutoff==.5)]
        cmp=fixed[fixed.Features==feat].set_index('Subject').sort_index()
        base=fixed[fixed.Features=='Original MP + HRV'].set_index('Subject').sort_index()
        for metric in ['F1','AUROC','BA','MCC']:
            dif=(cmp[metric]-base[metric]).to_numpy();boot=dif[rng.integers(len(dif),size=(10000,len(dif)))].mean(1)
            rows.append(dict(Scope=sc,Comparison=feat,Metric=metric,N=len(dif),mean_score=cmp[metric].mean(),subject_SD=cmp[metric].std(),mean_difference=dif.mean(),CI_low=np.quantile(boot,.025),CI_high=np.quantile(boot,.975),p=wilcoxon(dif).pvalue if np.any(dif!=0) else 1))
    pairs=pd.DataFrame(rows);p=pairs.p.to_numpy();order=np.argsort(p);adj=np.empty(len(p));adj[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]));pairs['Holm_p_20_tests']=adj;pairs.to_csv(O/'fixed_paired_comparisons.csv',index=False)
    data=pd.read_csv(O/'analysis_inputs.csv'); rows=[]
    for scope,d in [('All15',data),('Seven266',data[data.f525_depth.notna()]),('Seven261',data[data.candidate_cac.notna()])]:
        for sub,g in d[d.Split=='test'].groupby('Subject'):
            y=g.Label.to_numpy();score=rng.random(len(y))
            for label,s in [('Always stress',np.ones(len(y))),('Random seed 42',score)]:
                rows.append((scope,sub,label,*metrics(y,s,.5)))
    pd.DataFrame(rows,columns=['Scope','Subject','Control']+MET).to_csv(O/'dummy_controls.csv',index=False)
    # Confirm shared raw time in same-person offline segment sensitivity.
    v=pd.read_csv(O/'segment_control_inputs.csv.gz');v=v[(v.Segmentation=='FLUSS')&(v.Quantile==.05)]
    for s,g in v.groupby('Subject'):
        test=g[g.Split=='test'];shared=set(g[g.Split=='calibration'].segment)
        disjoint.append((s,len(test),test.segment.isin(shared).sum()))
    pd.DataFrame(disjoint,columns=['Subject','Test','Test_sharing_calibration_segment']).to_csv(O/'segment_overlap.csv',index=False)
if __name__=='__main__':run()
