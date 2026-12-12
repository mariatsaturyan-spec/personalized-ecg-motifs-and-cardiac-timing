"""Show actual motif matches in pre-specified participants and windows."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from features import BASE,OUT,FS,V3,profiles

def main():
    wins=pd.read_csv(OUT/"window_features.csv")
    fig,axes=plt.subplots(2,2,figsize=(8.3,4.3),sharex=True)
    traces=[]
    for i,sub in enumerate(["S2","S8"]):
        selected=wins[(wins.Subject==sub)&(wins.Split=="test")]
        peaks=np.load(BASE/"rpeaks"/f"{sub}_peaks.npy")
        signal=np.load(BASE/"processed_ecg"/f"{sub}_ecg.npy",mmap_mode="r")
        with np.load(V3/f"{sub}_motifs.npz") as b: bank=b["motifs"]
        m=bank.shape[1]
        for j,(label,g) in enumerate(selected.groupby("Label")):
            w=g.sort_values("Start").iloc[0];start,stop=int(w.Start),int(w.End)
            seg=signal[start:stop]
            prof=np.array(list(profiles(seg,bank)))
            minimum=prof.min(axis=0)
            p=peaks[(peaks>=start)&(peaks<stop)]-start
            positions=[a+np.argmin(minimum[a:min(b,len(minimum))]) for a,b in zip(p[:-1],p[1:]) if a<min(b,len(minimum))]
            dist=minimum[positions];pos=positions[np.argmin(abs(dist-np.median(dist)))]
            k=np.argmin(prof[:,pos])
            a=bank[k];b=seg[pos:pos+m]
            a=(a-a.mean())/a.std();b=(b-b.mean())/b.std()
            np.testing.assert_allclose(np.sqrt(np.mean((a-b)**2)),minimum[pos],atol=1e-8)
            traces.append(pd.DataFrame(dict(Subject=sub,Label=label,window_start=start,
                                            query_start=start+pos,motif_rank=k+1,normalized_distance=minimum[pos],
                                            time_seconds=np.arange(m)/FS,reference_z=a,query_z=b)))
            ax=axes[i,j];time=np.arange(m)/FS
            ax.plot(time,a,color="#187a78",linewidth=1.4,label="Personal baseline motif")
            ax.plot(time,b,color="#b85a29",linewidth=1.05,linestyle="--",label="Held-out ECG")
            ax.set_title(f"{sub}   {'Baseline' if label==0 else 'Stress'}   ·   distance {minimum[pos]:.2f}",loc="left",fontsize=10)
            ax.spines[["top","right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            if j==0: ax.set_ylabel("ECG (z)",fontsize=9)
            if i==1: ax.set_xlabel("Seconds",fontsize=9)
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=2,loc="lower center",bbox_to_anchor=(.5,-.005),frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,.075,1,1))
    fig.savefig(OUT/"motif_examples.png",dpi=220,bbox_inches="tight")
    plt.close(fig)
    pd.concat(traces,ignore_index=True).to_csv(OUT/"motif_example_traces.csv",index=False)

if __name__=="__main__":
    main()
