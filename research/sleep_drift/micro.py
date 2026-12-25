"""Within-session block correlates. OFF detectors and readouts use disjoint units."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from events import detect
from fetch import AREAS, STATES


def cor(a,b):
    u,v = rankdata(a),rankdata(b)
    if np.ptp(u) and np.ptp(v):
        return np.corrcoef(u,v)[0,1]
    return np.nan


def held_out(x):
    rng = np.random.default_rng(20261225)
    rows = []
    for _ in range(16):
        a,b = np.array_split(rng.permutation(x.shape[2]),2)
        for i,j in ((a,b),(b,a)):
            detector = x[:,:,i].sum(2)
            reader = x[:,:,j].sum(2)
            target = reader.mean(1)
            off = np.zeros_like(detector,bool)
            for k,d in enumerate(detector):
                for l,h in zip(*detect(d)):
                    off[k,l:h] = True
            exposure = off.sum(1)
            # Expected readout for a uniform circular shift within each 20 s window.
            expected = exposure@target
            if expected>0:
                rows.append([cor(exposure,target),cor(exposure,(target-target.mean())**2),
                             reader[off].sum()/expected,exposure.sum()*.04])
    if not rows:
        return [np.nan,np.nan,np.nan,0.,0]
    return [*pd.DataFrame(rows).mean().values,len(rows)]


def main():
    lfp = {(r["day"],r["animal"],r["t"]):r for r in json.load(open("lfp.json"))}
    out,coverage = [],[]
    for r in json.load(open("annotations.json")):
        day,animal = r["day"],r["animal"]
        with np.load(day+"_"+animal+".npz") as z:
            for state in STATES:
                blocks = [b for b in r["blocks"] if b["state"]==state]
                meta = pd.DataFrame(blocks)
                for label in ("delta","theta"):
                    meta[label] = [lfp.get((day,animal,b["t"]),{}).get(label,np.nan) for b in blocks]
                key = dict(day=day,animal=animal,state=state)
                for win in [120,60,20]:
                    k = meta.groupby(["bout",meta.offset//win]).size()
                    coverage.append(dict(**key,win=win,n=len(blocks),bouts=meta.bout.nunique(),groups=len(k),
                                         single=int((k==1).sum()),paired=int(k[k>=2].sum())))
                for area in AREAS:
                    x = z[area+"_"+state].reshape(len(blocks),500,8,-1).sum(2)
                    rate = x.mean((1,2))
                    for term in ["delta","theta","ds","wake","edge"]:
                        if meta[term].isna().any():
                            continue
                        v = meta[term].to_numpy(float)
                        if term in ("wake","edge"):
                            v = -v
                        out.append(dict(**key,area=area,term=term,rate=cor(v,rate),
                                        deviation=cor(v,(rate-rate.mean())**2)))
                    mean,dev,ratio,secs,valid = held_out(x)
                    out.append(dict(**key,area=area,term="off",rate=mean,deviation=dev,
                                    relative=ratio,seconds=secs,splits=valid))
    q = pd.DataFrame(out)
    q.to_csv("micro_animals.csv",index=False,float_format="%.10g")
    agg = q.groupby(["day","state","area","term"]).agg(n=("rate","count"),mean=("rate","mean"),
          positive=("rate",lambda v:(v>0).sum()),deviation=("deviation","mean"),
          held_out=("relative","mean"),below_one=("relative",lambda v:(v<1).sum()),
          usable=("relative","count")).reset_index()
    agg.to_csv("micro.csv",index=False,float_format="%.10g")
    c = pd.DataFrame(coverage)
    c.to_csv("coverage.csv",index=False)
    print(c.groupby(["state","win"])[["n","bouts","groups","single","paired"]].sum().to_string())
    print(agg.query("state=='NREM' and term in ('delta','off','ds')").round(3).to_string(index=False))


if __name__=="__main__":
    main()
