from pathlib import Path
import numpy as np,pandas as pd,stumpy
R=Path('research');out=R/'final_sweep';g=pd.read_csv(R/'work/fluss_native700/all_candidates.csv')
w=pd.read_csv(R/'results/window_features.csv')
from functools import lru_cache
import sys
@lru_cache(maxsize=4)
def ideal(n):
    return stumpy.fluss.__globals__["_cac"].__globals__["_iac"](n,True,seed=0)
def parts(x,p,m):
    prof=stumpy.stump(x,m)
    arc,loc=stumpy.fluss(prof[:,1].astype('int64'),m,2,excl_factor=5,custom_iac=ideal(len(prof)).copy())
    k=int(loc[0]);rr=np.diff(p); pos=(p[1:]+p[:-1])/2
    def hr(mask):
        return 42000/np.median(rr[mask]) if np.any(mask) else 42000/np.median(rr)
    return [arc[k],arc[(len(arc)-1)//2],k/700-15,hr(pos>=k)-hr(pos<k)]
if __name__=='__main__':
    for s in (sys.argv[1:] or g.Subject.unique()):
        if (out/f"native_{s}.csv").exists():continue
        ecg=np.load(R/'data/processed_ecg'/f'{s}_ecg.npy',mmap_mode='r');p=np.load(R/'data/rpeaks'/f'{s}_peaks.npy');rows=[]
        for row in w[w.Subject.eq(s)].itertuples():
            x=ecg[row.Start:row.End];peaks=p[(p>=row.Start)&(p<row.End)]-row.Start
            record={'Subject':s,'Start':row.Start}
            for m in [525,1050]:
                record.update({f'f{m}_{name}':v for name,v in zip(['depth','center','offset','hrjump'],parts(x,peaks,m))})
            rows.append(record)
        pd.DataFrame(rows).to_csv(out/f'native_{s}.csv',index=False);print(s,flush=True)
