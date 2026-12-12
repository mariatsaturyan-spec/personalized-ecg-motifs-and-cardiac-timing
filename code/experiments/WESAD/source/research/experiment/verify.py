"""End-to-end checks against the independent archives and direct distance calculations."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from features import BASE,OUT,V3,profiles
from motifs import exact_profile,choose


def main():
    cal=pd.read_csv(OUT/"window_features.csv")
    test=pd.read_csv(OUT/"test_predictions.csv")
    assert len(cal)==1057 and cal[cal.Split=="calibration"].shape[0]==480
    n=cal[cal.Split=="test"].Label.value_counts().to_dict()
    assert n=={0:341,1:236}
    v=pd.read_csv(OUT/"score_reproduction.csv")[["phase5","strict5"]].to_numpy().max()
    p=pd.read_csv(OUT/"archived_prediction_parity.csv")
    assert p.decision_disagreements.sum()==0
    assert len(p)==75 and p.score_max_abs.max()<1e-5
    archive=pd.read_csv(OUT/"quality_archive_check.csv")
    assert len(archive)==90 and archive.F1_abs_diff.max()<1e-8
    historical=pd.read_csv(OUT/"historical_published_check.csv")
    assert historical.Subject.nunique()==len(historical)==15
    historical_error=historical.early_notebook_F1_absolute_difference.max()
    assert historical_error<=5.1e-5
    assert abs(historical.F1.mean()-.6465)<=5.1e-5
    refs=pd.read_csv(BASE/"reference.csv")
    log=[]
    for r in refs.itertuples():
        x=np.load(BASE/"processed_ecg"/f"{r.subject}_ecg.npy",mmap_mode="r")[r.start_sample:r.end_sample]
        with np.load(OUT/"adaptive_motifs"/f"{r.subject}.npz") as bank:
            m=bank["motifs"].shape[1];gap=int(np.ceil(m/4))
            for i,ds,p_expected in zip(bank["positions"],profiles(x,bank["motifs"]),bank["profile_distances"]):
                ds[max(0,i-gap):i+gap+1]=np.inf
                direct=float(ds.min()*np.sqrt(m))
                log.append(dict(Subject=r.subject,m=m,position=i,exact_profile_distance=p_expected,
                                direct_query_distance=direct,absolute_difference=abs(direct-p_expected)))
    validation=pd.DataFrame(log)
    validation.to_csv(OUT/"adaptive_motif_distance_check.csv",index=False)
    assert len(validation)==75 and validation.absolute_difference.max()<1e-5
    s2=refs[refs.subject=="S2"].iloc[0]
    x=np.load(BASE/"processed_ecg/S2_ecg.npy",mmap_mode="r")[s2.start_sample:s2.end_sample]
    entire=exact_profile(x,1050)
    pos=choose(entire,1050)
    with np.load(V3/"S2_motifs.npz") as f:
        frozen_pos=f["positions"]
        # CPU and GPU can choose opposite endpoints of a distance tie.
        delta=float(np.max(abs(np.sort(entire[pos])-np.sort(entire[frozen_pos]))))
        overlap=len(set(pos)&set(frozen_pos))
    assert delta<1e-6
    reports=pd.read_csv(OUT/"self_report_summary.csv").set_index("role")
    for key,stai,arousal in [("Baseline",10.8,2.5),("Stress",18.5,6.8)]:
        assert round(reports.loc[key,"anxiety_six_item_sum_mean"],1)==stai
        assert round(reports.loc[key,"arousal_mean"],1)==arousal
    versions={name:version(name) for name in ["numpy","scipy","pandas","scikit-learn","py-ecg-detectors","matplotlib"]}
    summary=dict(participants=15,calibration_windows=480,test_baseline=341,test_stress=236,
                 tested_anchor_predictions=5*577,test_decision_disagreements=int(p.decision_disagreements.sum()),
                 max_probability_difference=float(p.score_max_abs.max()),max_fixed_feature_error=float(v),
                 adaptive_motifs_verified=75,max_adaptive_nearest_distance_error=float(validation.absolute_difference.max()),
                 S2_fixed_motif_positions_common=overlap,S2_fixed_motif_distance_difference=delta,
                 noise_archive_checks=90,noise_max_F1_difference=float(archive.F1_abs_diff.max()),
                 historical_subjects_verified=len(historical),historical_mean_F1=float(historical.F1.mean()),
                 max_F1_difference_from_rounded_early_notebook=float(historical_error),
                 self_reports_verified=75,versions=versions,python=platform.python_version())
    (OUT/"verification.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
