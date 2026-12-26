"""Unstaged external DG recordings. Assess added CA1 and cortical references."""
import numpy as np
import pandas as pd
from segments import read,digest
from reference import band,project,cosine


def run():
    rng = np.random.default_rng(2705)
    rows = []
    archived = {r["asset"]:r for r in read("pairs") if r["area"]=="explore"}
    for uid,r in archived.items():
        with np.load(uid+".npz") as d:
            assert all(digest(d[k])==v for k,v in r["hashes"].items())
            ix = np.argsort(r["starts"])
            assert np.diff(np.sort(r["starts"])).min()>=20-1e-7
            raw = d["DG"][ix].astype(float)
            ref = {a:band(d[a][ix].mean(2)) for a in ("CA3","CA1","cortex")}
        j,k = (len(ix)+1)//2,raw.shape[2]
        for trial in range(32):
            pool = [band(raw[:,:,idx].mean(2)) for idx in np.array_split(rng.permutation(k),2)]
            for tag,extra in [("none",[]),("CA3",[]),("plus_CA1",["CA1"]),
                              ("plus_cortex",["cortex"]),("all",["CA1","cortex"]),
                              ("shift",["CA1","cortex"])]:
                X = np.stack([ref["CA3"]]+[ref[v] for v in extra],axis=2)
                if tag=="shift":
                    for h in (X[:j],X[j:]):
                        h[:,:,1:] = np.roll(h[:,:,1:],len(h)//2,axis=0)
                a,b = [z[j:] if tag=="none" else project(X,z,j)[0] for z in pool]
                sse = np.sum(a*a+b*b)
                base = sum(np.sum(z[j:]**2) for z in pool)
                v = cosine(a,b)
                rows.append(dict(asset=uid,animal=r["animal"],model=tag,draw=trial,
                        similarity=v,net=v-cosine(a,np.roll(b,len(b)//2,axis=0)),
                        covariance=np.mean(a*b)/np.sqrt(np.mean(pool[0][j:]**2)*np.mean(pool[1][j:]**2)),
                        prediction=1-sse/base))
    t = pd.DataFrame(rows)
    assert len(t)==576 and t.animal.nunique()==2 and np.isfinite(t.select_dtypes("number")).all().all()
    u = t.groupby(["asset","animal","model"]).mean(numeric_only=True).drop(columns="draw")
    u.to_csv("external_sessions.csv")
    m = u.groupby(["animal","model"]).mean()
    m.to_csv("external_mice.csv")
    print(m.round(5))
    print(m.groupby("model").mean().round(5))


if __name__=="__main__":
    run()
