"""Compare the archived 0.80 sample-level template SQI with the permissive spectral rule."""
from search import *
def run():
    root=R/'data/noise_robustness'
    candidates=pd.read_csv(root/'motif_candidate_sqi_coverage.csv')
    original=pd.read_csv(root/'original_motif_sqi_check.csv')
    df=candidates.merge(original,on=['Subject','Recording'],validate='1:1')
    spectral=pd.read_csv(root/'original_sqi_noise_per_subject.csv')
    df=df.merge(spectral,on=['Subject','Recording'],validate='1:1',how='left')
    df.groupby('Recording').agg(People=('Subject','size'),Template_valid_candidates_pct=('Valid_Percent','mean'),Mean_original_motifs_passing=('Passing_Original_Motifs','mean'),Spectral_windows_passing_pct=('Passing_Percent','mean')).reset_index().to_csv(O/'historical_sqi_coverage.csv',index=False)
    decisions=pd.read_csv(O/'noise_fallback_participant.csv')
    base=decisions[(decisions.Motif_gate=='ungated')&(decisions.Quality_rule=='orphanidou')&(decisions.Minimum_pass==0)][['Subject','Condition']+MET]
    grid=pd.read_csv(O/'participant_grid.csv.gz');hr=grid[(grid.Scope=='All15')&(grid.Split=='test')&(grid.Features=='HRV')&(grid.Classifier=='LR C=1')&(grid.Cutoff==.5)].set_index('Subject')
    d=base.merge(df,left_on=['Subject','Condition'],right_on=['Subject','Recording'],validate='1:1');assert len(d)==60
    rows=[]
    for r in d.itertuples():
        for feature,values,k in [('Valid candidate fraction',[.1,.25,.5,.75,.9],r.Valid_Percent/100),('Original motifs passing',[1,2,3,4,5],r.Passing_Original_Motifs)]:
            for cut in values:
                use=k<cut
                scores=hr.loc[r.Subject,MET] if use else [getattr(r,m) for m in MET]
                rows.append((r.Subject,r.Condition,feature,cut,use,*scores))
    z=pd.DataFrame(rows,columns=['Subject','Condition','Rule','Minimum','Use_HRV']+MET)
    z.to_csv(O/'historical_sqi_by_person.csv',index=False)
    z.groupby(['Condition','Rule','Minimum'])[['Use_HRV']+MET].mean().reset_index().to_csv(O/'historical_sqi_fallback.csv',index=False)
if __name__=='__main__':run()
