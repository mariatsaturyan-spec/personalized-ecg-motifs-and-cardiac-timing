"""Use the condition order in each participant's official questionnaire export."""
import csv
import numpy as np
import pandas as pd
from motifs import OUT,BASE
from questionnaires import DEST,obtain


def main():
    if len(list(DEST.glob("*_quest.csv")))!=15: obtain()
    result=[]
    for path in DEST.glob("*_quest.csv"):
        with path.open(encoding="utf-8-sig") as f: raw=list(csv.reader(f,delimiter=";"))
        def values(tag): return [[v.strip() for v in r[1:]] for r in raw if r and r[0].strip().rstrip(":")==tag]
        sub=values("# Subj")[0][0]
        order=values("# ORDER")[0][:5]
        stai,panas,sam=values("# STAI"),values("# PANAS"),values("# DIM")
        if set(order)!={"Base","TSST","Fun","Medi 1","Medi 2"} or not len(stai)==len(panas)==len(sam)==5:
            raise ValueError(f"Unexpected questionnaire layout: {sub}")
        for i,cond in enumerate(order):
            if cond.startswith("Medi"):
                previous=order[i-1]
                assert previous in ("TSST","Fun")
                role="Meditation after stress" if previous=="TSST" else "Meditation after amusement"
            else:
                role={"Base":"Baseline","TSST":"Stress","Fun":"Amusement"}[cond]
            items=np.array(stai[i][:6],int)
            stressed=int(panas[i][20]); arousal=int(sam[i][1])
            assert all((items>=1)&(items<=4)) and 1<=stressed<=5 and 1<=arousal<=9
            anxiety=sum(5-items[j] if j in (0,3,5) else items[j] for j in range(6))
            result.append(dict(Subject=sub,order=i+1,condition=cond,role=role,at_ease=items[0],relaxed=items[3],
                               stressed=stressed,anxiety_six_item_sum=anxiety,arousal=arousal))
    df=pd.DataFrame(result)
    assert len(df)==75 and df.Subject.nunique()==15 and len(set(df.Subject)-set(pd.read_csv(BASE/"reference.csv").subject))==0
    df.to_csv(OUT/"self_report_by_condition.csv",index=False)
    v=["relaxed","at_ease","stressed","anxiety_six_item_sum","arousal"]
    rows=[]
    for name,g in df.groupby("role"):
        row=dict(role=name,people=len(g))
        for col in v:
            row.update({f"{col}_median":g[col].median(),f"{col}_mean":g[col].mean(),
                        f"{col}_min":g[col].min(),f"{col}_max":g[col].max()})
        for k in range(1,5):row[f"relaxed_{k}"]=sum(g.relaxed==k)
        for k in range(1,6):row[f"stressed_{k}"]=sum(g.stressed==k)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"self_report_summary.csv",index=False)
    b=df[df.role=="Baseline"].set_index("Subject")
    s=df[df.role=="Stress"].set_index("Subject")
    pairs=pd.DataFrame({col:s[col]-b[col] for col in v})
    pairs.to_csv(OUT/"self_report_paired_changes.csv")
    print(pd.DataFrame(rows)[["role","relaxed_median","stressed_median","anxiety_six_item_sum_mean","arousal_mean"]].to_string(index=False))
    print("Baseline ratings and within-person changes")
    print(b.relaxed.value_counts().sort_index().to_dict(), b.stressed.value_counts().sort_index().to_dict())
    print("Stress rating higher:",sum(pairs.stressed>0),"Tied:",sum(pairs.stressed==0))
    print("Relaxed rating lower:",sum(pairs.relaxed<0),"Tied:",sum(pairs.relaxed==0))
    print(df[df.Subject.isin(["S7","S8","S9"])][["Subject","role","relaxed","stressed"]].to_string(index=False))


if __name__=="__main__":
    main()
