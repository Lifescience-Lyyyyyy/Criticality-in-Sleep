"""Conditional history increments on non-overlapping 400 ms bins, separate from d2."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import hilbert,sosfiltfilt
from reference import CUT,groups
from segments import read,digest
from markers import STATES
from scorelag import flips


def series(rate):
    return rate.reshape(len(rate),50,10).mean(2)


def history(a):
    return np.stack([a[:,6-lag:50-lag] for lag in [2,3,5]],axis=-1)


def direction(a,b,refs,n):
    y=a[:,6:]
    own=history(a)
    peer=history(b)
    off=peer.copy()
    for u in (off[:n],off[n:]):
        u[:]=np.roll(u,len(u)//2,axis=0)
    measured=[np.dstack((t[:,6:],history(t))) for t in refs]
    den=np.sum((y[n:]-y[:n].mean())**2)
    assert den>0
    def r2(*blocks):
        X=np.dstack([np.ones_like(y),*blocks])
        beta=np.linalg.lstsq(X[:n].reshape(-1,X.shape[2]),y[:n].ravel(),rcond=None)[0]
        return 1-np.sum((y[n:]-X[n:]@beta)**2)/den
    own_fit=r2(own)
    base=r2(own,*measured)
    full=r2(own,*measured,peer)
    shifted=r2(own,*measured,off)
    return dict(own=own_fit,shared=base-own_fit,peer=full-base,shift=shifted-base,
                aligned=full-shifted,unique_last=full-r2(own,*measured[:-1],peer),total=full)


def run():
    rows=[]
    rng=np.random.default_rng(71651)
    for r in read("verified_transfer"):
        if r["reason"]!="pass":continue
        with np.load(r["asset"]+".npz") as u:
            d=dict(u)
        assert {k:digest(a) for k,a in d.items()}==r["hash"]
        n=(r["blocks"]+1)//2
        outside=r["group"]=="external"
        if outside:
            parts=[np.array_split(rng.permutation(d["CA3"].shape[-1]),2) for _ in range(32)]
        else:
            parts=[groups(np.array(r["shank"]))]
        for i,s in enumerate(STATES[:2]):
            if outside:
                refs=[series(d[k][i].mean(2)) for k in ("CA1","RSC")]
                x=d["CA3"][i]
            else:
                x=d["DG"][i]
                amp=abs(hilbert(sosfiltfilt(CUT,d["field"][i],padlen=1250),axis=1))
                refs=[amp.reshape(len(x),50,500).mean(2)]
                if "CA3" in d:refs.append(series(d["CA3"][i].mean(2)))
            trial=[]
            for split in parts:
                a,b=[series(x[:,:,idx].mean(2)) for idx in split]
                trial.extend([direction(a,b,refs,n),direction(b,a,refs,n)])
            m={k:r[k] for k in ["animal","asset","group","date"]}
            rows.append(dict(m,state=s,**pd.DataFrame(trial).mean().to_dict()))
    q=pd.DataFrame(rows)
    assert np.allclose(q.own+q.shared+q.peer,q.total) and np.allclose(q.peer-q['shift'],q.aligned)
    q.to_csv("history_sessions.csv",index=False)
    u=q.groupby(["group","animal","date","state"]).mean(numeric_only=True).groupby(
        level=["group","animal","state"]).mean()
    u.to_csv("history_mice.csv")
    metrics=[]
    for g,v in u.groupby(level="group"):
        for k in u:
            t=v[k].unstack()
            delta=t.NREM-t.WAKE
            metrics.append(dict(group=g,term=k,wake=t.WAKE.mean(),nrem=t.NREM.mean(),delta=delta.mean(),
                                positive=sum(delta>0),animals=len(delta),p=flips(delta)))
    t=pd.DataFrame(metrics)
    t.to_csv("history_summary.csv",index=False)
    print(t.round(5).to_string(index=False))


if __name__=="__main__":
    run()
