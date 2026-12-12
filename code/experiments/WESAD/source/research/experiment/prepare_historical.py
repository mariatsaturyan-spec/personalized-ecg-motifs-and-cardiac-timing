"""Extract only baseline/stress ECG from official subject data when the project raw cache is absent."""
import codecs
import concurrent.futures
import os
import pickle
import struct
import tempfile
import time
import urllib.request
import zlib
import zipfile
from pathlib import Path
import numpy as np
from questionnaires import fetch_range, CentralDirectory, URL
from motifs import WORK

class NumpyReader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==("_codecs","encode"): return codecs.encode
        if module in {"numpy.core.multiarray","numpy._core.multiarray"} and name in {"_reconstruct","scalar"}:
            return getattr(np._core.multiarray,name)
        if module=="numpy" and name in {"ndarray","dtype"}: return getattr(np,name)
        if module in {"numpy.core.numeric","numpy._core.numeric"} and name=="_frombuffer":
            return np._core.numeric._frombuffer
        raise pickle.UnpicklingError(f"Unsupported pickle class {module}.{name}")

def save_pair(folder,s,ecg,lab):
    e=np.asarray(ecg,dtype=float).reshape(-1)
    labels=np.asarray(lab).reshape(-1)
    assert len(e)==len(labels)
    path=folder/f"{s}.npz"
    tmp=folder/f"{s}.part.npz"
    np.savez(tmp,baseline=e[labels==1],stress=e[labels==2])
    tmp.replace(path)

def download_member(info,folder):
    start=info.header_offset
    dest=folder/(Path(info.filename).stem+".pkl")
    if dest.exists() and dest.stat().st_size==info.file_size:return dest
    _,_,header=fetch_range(start,start+29)
    nl,xl=struct.unpack("<HH",header[26:30])
    assert header[:4]==b'PK\x03\x04'
    offset=start+30+nl+xl
    # Limit each HTTP response size. Disk space is released after extracting the ECG.
    step=10*1024*1024
    blocks=[(i,min(offset+info.compress_size-1,i+step-1)) for i in range(offset,offset+info.compress_size,step)]
    decoder=zlib.decompressobj(-15)
    crc=0
    def get(block): return fetch_range(*block)[2]
    tmp=dest.with_suffix(".part")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool,tmp.open("wb") as f:
        for chunk in pool.map(get,blocks):
            decoded=decoder.decompress(chunk)
            f.write(decoded);crc=zlib.crc32(decoded,crc)
        decoded=decoder.flush();f.write(decoded);crc=zlib.crc32(decoded,crc)
    assert decoder.eof and tmp.stat().st_size==info.file_size and crc==info.CRC
    tmp.replace(dest)
    return dest

def main():
    folder=WORK/"historical_raw"
    folder.mkdir(parents=True,exist_ok=True)
    from motifs import BASE
    import csv
    with (BASE/"reference.csv").open() as f:
        subjects={row["subject"] for row in csv.DictReader(f)}
    assert len(subjects)==15
    missing={s for s in subjects if not (folder/f"{s}.npz").is_file()}
    if not missing: return
    cache=BASE.parent/"wesad_all_subjects.pkl"
    if cache.exists():
        try:
            with cache.open("rb") as f: data=NumpyReader(f,encoding="latin1").load()
        except (pickle.UnpicklingError,EOFError) as exc:
            print(f"Cannot read the project raw cache ({exc}). Using the official archive.",flush=True)
        else:
            if isinstance(data,dict):
                for s in sorted(missing):
                    if s+"_ecg" in data and s+"_label" in data:
                        save_pair(folder,s,data[s+"_ecg"],data[s+"_label"])
                        missing.remove(s)
            del data
        if not missing: return
    first,size,tail=fetch_range(None,131072)
    with zipfile.ZipFile(CentralDirectory(first,size,tail)) as z:
        infos=[x for x in z.infolist() if x.filename.endswith(".pkl")]
    assert len(infos)==15
    infos.sort(key=lambda i:int(Path(i.filename).stem[1:]))
    for info in infos:
        sub=Path(info.filename).stem
        if sub not in missing: continue
        p=download_member(info,folder)
        with p.open("rb") as f: data=NumpyReader(f,encoding="latin1").load()
        save_pair(folder,sub,data["signal"]["chest"]["ECG"],data["label"])
        del data
        p.unlink()
        missing.remove(sub)
        print(sub,flush=True)
    assert not missing, f"Missing official WESAD subjects: {sorted(missing)}"

if __name__=="__main__":
    main()
