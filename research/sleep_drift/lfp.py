"""Read only compressed chunks intersecting the preselected hilus LFP windows."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import zlib
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from scipy.signal import welch
from urllib3.util.retry import Retry
import h5py
import remfile
from survey import source


def read(r):
    file = Path(r["day"]+"_"+r["animal"]+".lfp.json")
    if not r["refs"]:
        print("Missing hilus reference",file,flush=True)
        return []
    if file.exists():
        return json.loads(file.read_bytes())
    ch, = r["refs"]
    assert r["fs"]==1250 and r["compression"]=="gzip" and not r["shuffle"] and not r["fletcher"]
    fs = int(r["fs"])
    height,width = r["chunks"]
    starts = [round((b["t"]-r["start"])*fs) for b in r["blocks"]]
    needed = sorted({i//height for t in starts for i in (t,t+20*fs-1)})
    url,meta = source("000003",r)
    assert r["sha256"]==meta["digest"]["dandi:sha2-256"]
    with remfile.File(url) as remote,h5py.File(remote,"r") as f:
        d = f["processing/ecephys/LFP/lfp/data"]
        assert max(starts)+20*fs<=len(d) and min(starts)>=0
        offsets = [d.id.get_chunk_info_by_coord((h*height,ch)) for h in needed]
    waves = {}
    with requests.Session() as http:
        http.mount("https://", HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,status_forcelist=[429,500,502,503,504])))
        for h,info in zip(needed,offsets):
            assert info.filter_mask==0
            pos = info.byte_offset
            ran = f"{pos}-{pos+info.size-1}"
            with http.get(url,headers={"Range":"bytes="+ran},timeout=85,stream=True) as resp:
                assert resp.status_code==206 and resp.headers["Content-Range"].startswith("bytes "+ran+"/")
                buf = zlib.decompress(resp.content)
            waves[h] = np.frombuffer(buf,dtype="<i2").reshape(height,width)[:,ch%width].copy()
    out = []
    for block,t in zip(r["blocks"],starts):
        q,intra = divmod(t,height)
        v = waves[q][intra:intra+fs*20]
        if len(v)<fs*20:
            v = np.r_[v,waves[q+1][:fs*20-len(v)]]
        assert len(v)==20*fs and np.std(v)>0
        freq,p = welch(v.astype(float),fs,nperseg=4*fs,noverlap=2*fs)
        def power(a,b):
            return p[(freq>=a)&(freq<b)].sum()
        denom = power(.5,30)
        out.append(dict(day=r["day"],animal=r["animal"],t=block["t"],ref=int(ch),
                        delta=power(.5,4)/denom,theta=power(5,10)/denom,
                        clipped=np.mean((v==-32768)|(v==32767))))
    file.write_text(json.dumps(out,allow_nan=False))
    print(file,len(needed),len(out),flush=True)
    return out


if __name__=="__main__":
    sessions = json.load(open("annotations.json"))
    with ThreadPoolExecutor(5) as pool:
        rows = [x for results in pool.map(read,sessions) for x in results]
    assert len(rows)==sum(len(r["blocks"]) for r in sessions if r["refs"])
    print(len(rows),"LFP windows. Maximum fraction at ADC limits",max(r["clipped"] for r in rows))
    Path("lfp.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
