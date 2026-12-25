"""Use non-overlapping field windows as well as non-overlapping spike controls."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import h5py, remfile
import numpy as np
import pandas as pd
from scipy.signal import periodogram
from survey import source
from extract import lfp_chunks, lfp_read
from response import center, windows, weights
from aligned import cross
from score import AREAS


def fields(row):
    key = row["asset"]
    cache = Path(key+".fields.npz")
    if cache.exists():
        return
    url,m = source("000003",{"asset_id":key})
    assert m["digest"]["dandi:sha2-256"]==row["sha256"]
    with remfile.File(url) as stream,h5py.File(stream,"r") as f:
        parts = lfp_chunks(f,row["starts"])
    assert parts[0]==row["channel"]
    raw = lfp_read(url,*parts)
    assert sha256(raw.tobytes()).hexdigest()==row["field_sha"]
    w = raw.reshape(-1,4,6250)
    earlylate = np.stack([w[:,:,:2500],w[:,:,-2500:]])
    f,p = periodogram(earlylate.astype(float),fs=1250,window="hann")
    band = p[...,(f>=.5)&(f<=4)].sum(-1)
    ratio = band/p[...,(f>=.5)&(f<=30)].sum(-1)
    assert np.all((ratio>0)&(ratio<1))
    np.savez(cache,relative=-ratio,absolute=np.log(band))


def evaluate(row):
    key = row["asset"]
    rng = np.random.default_rng(int(key[:8],16))
    with np.load(key+".fields.npz") as z:
        ref = [[center(q) for q in z[k]] for k in ("relative","absolute")]
    with np.load(key+".npz") as z:
        series = {a:windows(z[a]) for a in AREAS}
    k = min(ys[0].shape[2]//2 for ys in series.values())
    for a,b in (AREAS,AREAS[::-1]):
        full,y0,y1 = series[a]
        w = weights(full.shape[2],k,rng)
        p = [q.mean(2) for q in series[b][1:]]
        scores = {}
        for name,controls in (("opposite",[]),("relative",ref[:1]),("absolute",ref[1:]),("both",ref)):
            x0,x1 = [np.dstack([p[i]]+[v[i] for v in controls]) for i in (0,1)]
            scores[name] = cross(y0,y1,x0,x1,w)
        yield dict(asset=key,day=row["day"],area=a,animal=row["animal"],**scores)


if __name__=="__main__":
    samples = {x["asset"]:x["starts"] for x in json.load(open("reserved.json"))}
    rows = [dict(r,starts=samples[r["asset"]]) for r in json.load(open("reference.json"))
            if r["day"]!="unstaged" and r["status"]=="ok"]
    assert len(rows)==38
    with ProcessPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(fields,rows),1):
            if i%5==0:
                print(i,"field arrays matched",flush=True)
    df = pd.DataFrame([v for row in rows for v in evaluate(row)])
    old = pd.read_csv("aligned_sessions.csv")
    target = old[(old.subset=="all")&(old.model=="segmented")&(old.day!="unstaged")]
    align = df.merge(target,on=["asset","area"],validate="1:1")
    assert len(align)==76 and np.allclose(align.opposite,align.net)
    df.to_csv("fields_sessions.csv",index=False)
    mice = pd.concat([df,df.assign(day="combined")]).groupby(["day","area","animal"]).mean(numeric_only=True)
    mice.to_csv("fields_animals.csv")
    print(mice.groupby(level=[0,1]).mean().round(5).to_string())
    print((mice>0).groupby(level=[0,1]).sum().to_string())
