"""Discover five recurring baseline waveforms at a participant-specific length."""
import ctypes
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

FS = 700
BASE = Path(os.environ.get("WESAD_FAIR", "research/data"))
OUT = Path(os.environ.get("WESAD_OUT", "research/results"))
WORK = Path(os.environ.get("WESAD_WORK", "research/work"))
HERE = Path(__file__).resolve().parent


def rolling_stats(values, m):
    x = np.asarray(values, dtype=np.float64)
    s = np.r_[0., np.cumsum(x)]
    s2 = np.r_[0., np.cumsum(x*x)]
    mu = (s[m:]-s[:-m]) / m
    energy = s2[m:]-s2[:-m] - m*mu*mu
    if np.any(energy <= 1e-12) or not np.isfinite(energy).all():
        raise ValueError("Invalid or constant ECG subsequence")
    return mu, 1 / np.sqrt(energy)


def exact_profile(x, m, threads=6, valid=None):
    WORK.mkdir(parents=True, exist_ok=True)
    shared = WORK / "profile.so"
    if not shared.exists() or shared.stat().st_mtime < (HERE / "profile.cpp").stat().st_mtime:
        subprocess.run(["g++","-O3","-march=native","-fopenmp","-fPIC","-shared",
                        str(HERE/"profile.cpp"),"-o",str(shared)], check=True)
    x = np.ascontiguousarray(x, dtype=np.float64)
    mu, inv = rolling_stats(x,m)
    if valid is not None:
        if valid.shape != inv.shape: raise ValueError("Eligibility mask length mismatch")
        inv[~valid]=0
    out = np.empty_like(mu)
    pointer = np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags="C_CONTIGUOUS")
    run = ctypes.CDLL(str(shared.resolve())).self_profile
    run.argtypes = [pointer,ctypes.c_int,ctypes.c_int,pointer,pointer,ctypes.c_int,pointer]
    run.restype = None
    run(x,len(x),m,mu,inv,threads,out)
    if np.isnan(out).any() or (valid is None and not np.isfinite(out).all()):
        raise ValueError("Nonfinite Matrix Profile")
    return out


def check_reference_algorithm():
    rng = np.random.default_rng(310)
    for m in (15,32,61):
        small = rng.normal(size=390)
        w = sliding_window_view(small,m)
        z = (w-w.mean(1,keepdims=True))/w.std(1,keepdims=True)
        d = np.linalg.norm(z[:,None,:]-z[None,:,:],axis=-1)
        ids = np.arange(len(w))
        d[np.abs(ids[:,None]-ids) <= int(np.ceil(m/4))] = np.inf
        np.testing.assert_allclose(exact_profile(small,m),d.min(1),atol=1e-9,rtol=1e-9)
        allowed=rng.random(len(w))<0.24
        d[~allowed,:]=np.inf
        d[:,~allowed]=np.inf
        np.testing.assert_allclose(exact_profile(small,m,valid=allowed),d.min(1),atol=1e-9,rtol=1e-9)


def choose(profile,m):
    # Break numerical ties symmetrically between the two ends of a motif pair.
    # At this precision, choose the earlier occurrence when both ends tie.
    order = np.argsort(np.round(profile,9),kind="stable")
    selected = []
    for i in order:
        if all(abs(int(i)-j)>m for j in selected):
            selected.append(int(i))
            if len(selected)==5:
                break
    if len(selected)!=5:
        raise ValueError("Insufficient distinct motif starts")
    return np.array(selected)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    md = OUT / "adaptive_motifs"
    md.mkdir(exist_ok=True)
    check_reference_algorithm()
    ref = pd.read_csv(BASE/"reference.csv")
    logs=[]
    for r in ref.itertuples():
        sub=r.subject
        x=np.load(BASE/"processed_ecg"/f"{sub}_ecg.npy",mmap_mode="r")[r.start_sample:r.end_sample]
        peaks=np.load(BASE/"rpeaks"/f"{sub}_peaks.npy",allow_pickle=False)
        local=peaks[(peaks>=r.start_sample)&(peaks<r.end_sample)]
        rr=np.diff(local)
        if len(x)!=300*FS or len(rr)<5 or min(rr)<=0:
            raise ValueError(f"Invalid reference for {sub}")
        m=int(np.rint(2*np.median(rr)))
        filename=md/f"{sub}.npz"
        t=time.monotonic()
        if not filename.exists():
            profile=exact_profile(x,m)
            pos=choose(profile,m)
            np.savez_compressed(filename,positions=pos,motifs=np.array([x[i:i+m] for i in pos]),
                                profile_distances=profile[pos],m=m)
        with np.load(filename) as saved:
            assert saved['m']==m
            pos=saved['positions']
            np.testing.assert_array_equal(saved['motifs'],np.array([x[i:i+m] for i in pos]))
            assert np.all(np.diff(np.sort(pos))>m)
            lows=saved['profile_distances']
        logs.append(dict(Subject=sub,reference_start=r.start_sample,reference_end=r.end_sample,
                         reference_rr_intervals=len(rr),median_rr_seconds=np.median(rr)/FS,
                         motif_samples=m,motif_seconds=m/FS,
                         positions=" ".join(map(str,pos)),profile_distances=" ".join(f"{v:.8f}" for v in lows)))
        print(f"{sub}: m={m}; {time.monotonic()-t:.1f} seconds",flush=True)
        pd.DataFrame(logs).to_csv(OUT/"duration_by_participant.csv",index=False)


if __name__=="__main__":
    main()
