"""Read only the questionnaire CSVs and documentation from the official WESAD archive."""
import concurrent.futures
import io
import os
import re
import struct
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

URL="https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download/WESAD.zip"
DEST=Path(os.environ.get("WESAD_QUEST","research/data/questionnaires"))


def fetch_range(start,stop):
    span=f"bytes={start}-{stop}" if start is not None else f"bytes=-{stop}"
    key=span.replace("=","").replace("-","_")
    for attempt in range(3):
        try:
            req=urllib.request.Request(URL+"?range="+key,headers={"Range":span,"Accept-Encoding":"identity"})
            with urllib.request.urlopen(req,timeout=45) as r:
                if r.status!=206:
                    raise ValueError("Archive server did not honor the byte range")
                match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers["Content-Range"])
                first,last,total=map(int,match.groups())
                assert first==(start if start is not None else max(0,total-stop))
                assert last==(stop if start is not None else total-1)
                data=r.read(last-first+1)
                assert len(data)==last-first+1
                return first,total,data
        except Exception:
            if attempt==2: raise
            time.sleep(1)


class CentralDirectory(io.RawIOBase):
    def __init__(self,offset,total,tail):
        self.offset,self.total,self.tail=offset,total,tail
        self.pos=0
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self,pos,whence=0):
        self.pos=(0,self.pos,self.total)[whence]+pos
        if self.pos<0: raise OSError()
        return self.pos
    def read(self,n=-1):
        if n<0: n=self.total-self.pos
        if self.pos<self.offset:
            raise ValueError("Central directory exceeds the requested tail")
        data=self.tail[self.pos-self.offset:self.pos-self.offset+n]
        self.pos+=len(data)
        return data


def obtain():
    DEST.mkdir(exist_ok=True,parents=True)
    first,size,tail=fetch_range(None,131072)
    with zipfile.ZipFile(CentralDirectory(first,size,tail)) as z:
        files=[x for x in z.infolist() if re.search(r'/S\d+_quest\.csv$',x.filename,re.I)
               or re.search(r'wesad_readme\.pdf$',x.filename,re.I)]
    def get(info):
        name=Path(info.filename).name
        path=DEST/name
        if path.exists() and zlib.crc32(path.read_bytes())==info.CRC: return name
        # The local member header permits up to 64 KiB extra data. Fetch enough
        # bytes for this small member, then verify the decompressed length/CRC.
        pos=info.header_offset
        _,_,blob=fetch_range(pos,min(size-1,pos+30+len(info.filename.encode())+65535+info.compress_size))
        assert blob[:4]==b'PK\x03\x04'
        nl,xl=struct.unpack("<HH",blob[26:30])
        begin=30+nl+xl
        comp=blob[begin:begin+info.compress_size]
        if info.compress_type==8: decoded=zlib.decompress(comp,-15)
        elif info.compress_type==0: decoded=comp
        else: raise ValueError("Unsupported compression")
        assert len(decoded)==info.file_size and zlib.crc32(decoded)==info.CRC
        path.write_bytes(decoded)
        return name
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for name in pool.map(get,files): print(name,flush=True)
    assert len(list(DEST.glob("*_quest.csv")))==15


if __name__=="__main__":
    obtain()
