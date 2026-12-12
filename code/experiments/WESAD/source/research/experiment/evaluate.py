"""Participant-level evaluation, calibration-only selection, and paired inference."""
import itertools
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (f1_score,roc_auc_score,average_precision_score,balanced_accuracy_score,
                             matthews_corrcoef,accuracy_score,precision_score,recall_score,confusion_matrix)
from features import BASE,OUT,KEY,STRICT,V3,FS

HRV=["Delta_HR","Delta_logRMSSD"]
ANCHORS={"Fixed phase MP":"Original_MP_only","Fixed strict MP":"Beat_A_only",
         "Fixed phase MP + HRV":"Original_MP_plus_HRV","Fixed strict MP + HRV":"Beat_A_plus_HRV",
         "HRV":"HRV_only"}
CONFIG=[f"{kind}_strict{k}" for kind in ("fixed","adaptive") for k in (5,3,1)]
COMPARISONS=[("Fixed strict MP","Paper rule"),("Fixed phase MP + HRV","Paper rule"),
             ("Adaptive strict MP","Fixed strict MP"),("Adaptive phase MP","Fixed phase MP"),
             ("Selected strict MP","Fixed strict MP"),("Selected strict MP + HRV","HRV")]
STATS=["F1","AUROC","AP","BA","MCC","Precision","Recall","Specificity","Accuracy"]


def fit(x,y):
    return make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=42)).fit(x,y)


def metrics(y,p,dec):
    tn,fp,fn,tp=confusion_matrix(y,dec,labels=[0,1]).ravel()
    return dict(F1=f1_score(y,dec,zero_division=0),AUROC=roc_auc_score(y,p),
                AP=average_precision_score(y,p),BA=balanced_accuracy_score(y,dec),
                MCC=matthews_corrcoef(y,dec),Precision=precision_score(y,dec,zero_division=0),
                Recall=recall_score(y,dec,zero_division=0),Specificity=tn/(tn+fp),
                Accuracy=accuracy_score(y,dec),TN=tn,FP=fp,FN=fn,TP=tp)


def calibrated_design(cal):
    rows=[]
    for subject,group in cal.groupby("Subject"):
        first=group.groupby("Label").Start.transform("min")
        early=group[group.End<=first+90*FS]
        late=group[group.Start>=first+90*FS]
        assert len(early)==len(late)==14
        for label in (0,1):
            assert early[early.Label==label].End.max()<=late[late.Label==label].Start.min()
        for col in CONFIG:
            m=fit(early[[col]],early.Label)
            p=m.predict(late[[col]])
            rows.append(dict(Subject=subject,configuration=col,validation_F1=f1_score(late.Label,p,zero_division=0)))
    scores=pd.DataFrame(rows)
    selections=[]
    for held_out in cal.Subject.unique():
        group=scores[scores.Subject!=held_out]
        assert group.Subject.nunique()==14
        means=group.groupby("configuration").validation_F1.mean().reindex(CONFIG)
        best=next(col for col in CONFIG if means[col]>=means.max()-1e-12)
        selections.append(dict(Subject=held_out,chosen=best,other_people=14,validation_F1=means[best]))
    return scores,pd.DataFrame(selections)


def signflip(d):
    d=np.asarray(d,float)
    d[np.abs(d)<1e-12]=0
    nonzero=d[d!=0]
    if not len(nonzero): return 1.
    signs=np.array(list(itertools.product((-1,1),repeat=len(nonzero))))
    return float(np.mean(np.abs(signs@nonzero)>=abs(nonzero.sum())-1e-12))


def holm(p):
    a=np.asarray(p);order=np.argsort(a,kind="stable")
    out=np.empty_like(a)
    out[order]=np.minimum(1,np.maximum.accumulate(a[order]*np.arange(len(a),0,-1)))
    return out


def summarize(preds):
    return pd.DataFrame([dict(Subject=s,Model=m,**metrics(g.Label,g.Score,g.Prediction))
                         for (s,m),g in preds.groupby(["Subject","Model"])])


def main():
    full=pd.read_csv(OUT/"window_features.csv")
    ds=pd.read_csv(OUT/"device_features.csv")
    cv,selector=calibrated_design(full[full.Split=="calibration"])
    cv.to_csv(OUT/"calibration_grid.csv",index=False)
    selector.to_csv(OUT/"selected_settings.csv",index=False)
    paper=pd.read_csv(V3/"results.csv").set_index("Subject")
    frozen=pd.read_csv(BASE/"final_fair_ablation/predictions.csv")
    frozen=frozen[~frozen.Model.str.startswith("Beat_A_")]
    fixedstrict=pd.read_csv(STRICT/"strict_option_a_predictions.csv").rename(columns={"True_Label":"Label"})
    frozen=pd.concat([frozen,fixedstrict],ignore_index=True)
    preds=[];device=[];diag=[];validation=[];coeff=[]
    def record(g,name,p,d):
        z=g[["Subject","Label","Start","End"]].copy()
        z["Model"]=name;z["Score"]=p;z["Prediction"]=np.asarray(d,dtype=int)
        return z
    for s,g in full.groupby("Subject",sort=False):
        c=g[g.Split=="calibration"];t=g[g.Split=="test"]
        pick=selector.set_index("Subject").loc[s,"chosen"]
        baseline=c[c.Label==0].MP_Score.to_numpy()
        y=c.Label
        thresholds=np.percentile(baseline,np.arange(50,100))
        f1s=[f1_score(y,c.MP_Score>th,zero_division=0) for th in thresholds]
        best=np.argmax(f1s)
        assert best+50==paper.loc[s,'Percentile']
        z=record(t,"Paper rule",t.MP_Score,(t.MP_Score>thresholds[best]))
        for src,dst in [("F1","F1"),("AUROC","AUROC"),("BA","Balanced_Accuracy"),("MCC","MCC")]:
            np.testing.assert_allclose(metrics(t.Label,z.Score,z.Prediction)[src],paper.loc[s,dst],atol=1e-10)
        preds.append(z)
        models={"Fixed phase MP":["fixed_phase5"],"Fixed strict MP":["fixed_strict5"],
                "Adaptive phase MP":["adaptive_phase5"],"Adaptive strict MP":["adaptive_strict5"],
                "Fixed phase MP + HRV":["fixed_phase5",*HRV],"Fixed strict MP + HRV":["fixed_strict5",*HRV],
                "Adaptive phase MP + HRV":["adaptive_phase5",*HRV],
                "Adaptive strict MP + HRV":["adaptive_strict5",*HRV],
                "Selected strict MP":[pick],"Selected strict MP + HRV":[pick,*HRV],"HRV":HRV}
        for name,cols in models.items():
            m=fit(c[cols],c.Label)
            score=m.predict_proba(t[cols])[:,1]
            z=record(t,name,score,score>=.5)
            preds.append(z)
            for col,v in zip(cols,m[-1].coef_[0]):
                coeff.append(dict(Subject=s,Model=name,Feature=col,Standardized_Coefficient=v))
            if name in ANCHORS:
                a=frozen[(frozen.Subject==s)&(frozen.Model==ANCHORS[name])]
                chk=z.merge(a,on=["Subject","Label","Start","End"],validate="one_to_one",suffixes=("","_saved"))
                assert len(chk)==len(t)
                validation.append(dict(Subject=s,Model=name,score_max_abs=np.abs(chk.Score-chk.Score_saved).max(),
                                       decision_disagreements=int(sum(chk.Prediction!=chk.Prediction_saved))))
            if name in ["Fixed strict MP","Fixed strict MP + HRV"]:
                for mode,dg in ds[ds.Subject==s].groupby("transformation"):
                    ts=t.merge(dg[KEY+["strict5"]],on=KEY,validate="one_to_one")
                    assert len(ts)==len(t)
                    reference_p=m.predict_proba(ts[cols])[:,1]
                    delta=ts.strict5-ts.fixed_strict5
                    ts["fixed_strict5"]=ts.strict5
                    p=m.predict_proba(ts[cols])[:,1]
                    dev=record(ts,name,p,p>=.5)
                    dev["transformation"]=mode
                    dev["reference_score"]=reference_p
                    dev["mp_feature_delta"]=delta
                    device.append(dev)
        for label,model_name in [("HR only","HR_only"),("Fixed beat templates","Beat_B_only"),
                                 ("Fixed beat templates + HRV","Beat_B_plus_HRV"),("Always stress","Always_stress"),("Random","Random")]:
            arr=frozen[(frozen.Subject==s)&(frozen.Model==model_name)].copy()
            assert len(arr)==len(t)
            arr["Model"]=label
            preds.append(arr)
    pred=pd.concat(preds,ignore_index=True)
    assert (pred.groupby("Model").size()==577).all() and not pred.duplicated(["Subject","Start","End","Model"]).any()
    pred.to_csv(OUT/"test_predictions.csv",index=False)
    valid=pd.DataFrame(validation)
    valid.to_csv(OUT/"archived_prediction_parity.csv",index=False)
    assert not valid.decision_disagreements.any(),valid
    pd.DataFrame(coeff).to_csv(OUT/"coefficients.csv",index=False)
    summary=summarize(pred)
    summary.to_csv(OUT/"participant_metrics.csv",index=False)
    rng=np.random.default_rng(90517)
    boots=rng.integers(0,15,(20000,15))
    logs=[]
    for name,g in summary.groupby("Model"):
        g=g.sort_values("Subject")
        assert len(g)==15
        vals=g.F1.to_numpy()
        lo,hi=np.quantile(vals[boots].mean(1),[.025,.975])
        logs.append(dict(Model=name,N=15,**g[STATS].mean().to_dict(),F1_SD=vals.std(ddof=1),
                         F1_CI_low=lo,F1_CI_high=hi,**g[["TN","FP","FN","TP"]].sum().to_dict()))
    pd.DataFrame(logs).to_csv(OUT/"main_results.csv",index=False)
    effect=[]
    for first,second in COMPARISONS:
        a=summary[summary.Model==first].set_index("Subject").sort_index()
        b=summary[summary.Model==second].set_index("Subject").sort_index()
        assert a.index.equals(b.index)
        d=(a.F1-b.F1).to_numpy(); lo,hi=np.quantile(d[boots].mean(1),[.025,.975])
        effect.append(dict(First=first,Second=second,delta_F1=d.mean(),CI_low=lo,CI_high=hi,
                           p_signflip=signflip(d.copy()),better=sum(d>1e-12),tied=sum(abs(d)<=1e-12),worse=sum(d< -1e-12),
                           delta_AUROC=(a.AUROC-b.AUROC).mean()))
    effects=pd.DataFrame(effect)
    effects["p_Holm"]=holm(effects.p_signflip)
    effects.to_csv(OUT/"paired_comparisons.csv",index=False)
    dev=pd.concat(device,ignore_index=True)
    dev.to_csv(OUT/"device_predictions.csv",index=False)
    rows=[]
    for (mode,name),g in dev.groupby(["transformation","Model"]):
        mt=summarize(g)
        rows.append(dict(transformation=mode,Model=name,**mt[STATS].mean().to_dict(),
                        n_changed_decisions=sum((g.reference_score>=.5)!=g.Prediction),
                        median_abs_feature_change=g.mp_feature_delta.abs().median(),
                        max_abs_feature_change=g.mp_feature_delta.abs().max(),
                        max_abs_probability_change=(g.Score-g.reference_score).abs().max()))
    pd.DataFrame(rows).to_csv(OUT/"device_summary.csv",index=False)
    duration=pd.read_csv(BASE/"calibration_duration/duration_predictions.csv")
    d=duration[(duration.Stress_Minutes==1)&(duration.Model=="MP_plus_HRV")].rename(columns={"True_Label":"Label"})
    assert len(d)==577
    for cut in [.5,.2]:
        p=d.copy()
        p["Prediction"]=(p.Score>=cut).astype(int)
        mt=summarize(p)
        diag.append(dict(threshold=cut,**mt[STATS].mean().to_dict(),**mt[["TN","FP","FN","TP"]].sum().to_dict()))
    pd.DataFrame(diag).to_csv(OUT/"one_minute_cutoff.csv",index=False)


if __name__=="__main__":
    main()
