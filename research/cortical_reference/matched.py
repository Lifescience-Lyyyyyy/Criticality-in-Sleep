"""Exploratory shank sensitivity with identical units and group sizes within every draw."""
import json
import numpy as np,pandas as pd
from response import banks,weights,windows
from single import contrast


def matched(r):
    key=r["asset"]
    groups=[banks(np.array(r[a])) for a in ("DG","CA3")]
    k=min(len(g) for pair in groups for g in pair)
    if k<2:return
    rng=np.random.default_rng(int(key[:8],16))
    shuffle=np.random.default_rng(int(key[:8],16)+219)
    views=[]
    with np.load(key+".npz") as z:
        for area,pool in zip(("DG","CA3"),groups):
            counts=z[area]
            w=weights(counts.shape[2],k,rng,pool)
            mixed=np.zeros_like(w)
            for j in range(w.shape[-1]):
                chosen=np.flatnonzero(w[:,:,j].sum(0))
                a,b=shuffle.permutation(chosen).reshape(2,k)
                mixed[0,a,j]=mixed[1,b,j]=1/k
            assert np.array_equal(w.sum(0),mixed.sum(0))
            views.append([[np.stack([x@u for u in mat],axis=-1) for x in windows(counts)] for mat in (mixed,w)])
    for label,d,c in (("neither",0,0),("DG",1,0),("CA3",0,1),("both",1,1)):
        q=[np.concatenate(pair,axis=-1) for pair in zip(views[0][d],views[1][c])]
        for window,i,j in (("same",0,0),("gap",1,2)):
            val=contrast(q[i],q[j])
            yield dict(asset=key,animal=r["animal"],window=window,separate=label,k=k,**val)


if __name__=="__main__":
    rows=[r for r in json.load(open("reference.json")) if r["status"]=="ok" and r["day"]!="unstaged"]
    df=pd.DataFrame([v for r in rows for v in matched(r)])
    assert df.asset.nunique()==29
    x=df.groupby(["window","animal","separate"]).delta.mean().unstack()
    old=pd.read_csv("site_animals.csv").set_index(["window","animal"])
    assert np.allclose(x.both,old.delta,atol=1e-10)
    print(x.round(5).to_string())
    print(x.groupby(level=0).mean().round(6).to_string())
    df.to_csv("matched_sessions.csv",index=False)
    x.to_csv("matched_animals.csv")
