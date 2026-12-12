from search import *
def run():
    from scipy.stats import wilcoxon
    z=pd.read_csv(O/'event_sweep.csv',keep_default_na=False);keys=['Quantile','Min_HR_rise','Gate'];hold=[]
    for sub in z.Subject.unique():
        train=z[z.Subject!=sub].groupby(keys)[['Hit','Alerts','Baseline_alerts']].sum().reset_index()
        train['f']=2*train.Hit/(train.Alerts+6);r=train.sort_values(['f','Baseline_alerts'],ascending=[False,True]).iloc[0]
        test=z[z.Subject==sub]
        for col in keys:test=test[test[col]==r[col]]
        hold.append(test)
    pd.concat(hold).to_csv(O/'event_rule_held_person.csv',index=False)
    # Record detection coverage with stricter gates on windowed, uncorrupted test data.
    decisions=pd.read_csv(O/'quality_decisions.csv');counts=decisions.groupby(['Gate','Minimum','Policy'])
    a=counts[MET].mean();a['test_covered_by_gate']=counts.Pass.sum();a['stress_covered_by_gate']=counts.Pass_stress.sum();a['people_with_both_classes']=counts.F1.count();a.reset_index().to_csv(O/'quality_policy_summary.csv',index=False)
    z=pd.read_csv(O/'segment_held_person.csv')
    z.groupby(['Segmentation','Quantile'])[MET].mean().reset_index().to_csv(O/'segment_held_means.csv',index=False)
    # Summarize existing 0 dB paired comparisons alongside abstention coverage.
    cases=pd.read_csv(R/'results/quality_cases.csv');rows=[]
    for (condition,method),g in cases.groupby(['Condition','Method']):
        g=g[g.complete].set_index('Subject')
        ref=cases[(cases.Condition==condition)&(cases.Method=='ungated')].set_index('Subject').loc[g.index]
        row={'Condition':condition,'Method':method,'People_covered':len(g),'People_requested':15}
        for m in ['F1','AUROC','BA','MCC']:row.update({m:g[m].mean(),'Delta_'+m:(g[m]-ref[m]).mean()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(O/'reference_gate_classification.csv',index=False)
if __name__=='__main__':run()
