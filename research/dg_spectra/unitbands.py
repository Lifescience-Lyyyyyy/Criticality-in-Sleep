"""Exploratory split of late changes into slow and fast power per spike."""
import numpy as np
import pandas as pd
from factor import read,digest
from scorelag import flips

KEY=["group","animal","date"]


def check():
    # Each pair of distinct spikes is retained with probability m(m-1)/N(N-1).
    from itertools import combinations
    a=np.array([1,1,2,17,95,102,202])
    vectors=np.exp(-2j*np.pi*a/500)
    for m in (1,2,4,7):
        observed=np.mean([abs(vectors[list(s)].sum())**2/m for s in combinations(range(len(a)),m)])
        assert np.isclose(observed,1+(m-1)/(len(a)-1)*(abs(vectors.sum())**2/len(a)-1))


def run():
    check()
    recorded=pd.read_csv("rates.csv").set_index(["asset","state"])
    rows=[]
    for q in read("cohort"):
        if q["reason"]!="pass":continue
        with np.load(q["asset"]+".npz") as f:
            x=f["DG"]
        assert digest(x)==q["DG"]
        v=x[:,20:]
        n=v.sum((1,2)).astype(float)
        ok=n.min(0)>=20
        n=n[:,ok]
        powers=(abs(np.fft.rfft(v[:,:,:,ok],axis=2))**2).sum(1)
        p=np.stack([powers[:,1:11].mean(1),powers[:,11:41].mean(1)],axis=1)/n[:,None]
        expect=1+(p-1)*((n.min(0)-1)/(n-1))[:,None]
        assert p.min()>0 and expect.min()>0
        for model,u in (("raw",p),("matched",expect)):
            slow,fast=np.log(u).transpose(1,0,2)
            for i,state in enumerate(["WAKE","NREM"]):
                ratio=fast[i]-slow[i]+np.log(3)
                if model=="raw":
                    assert np.isclose(np.median(ratio),recorded.loc[(q["asset"],state),"robust_median"])
                rows.append(dict({k:q[k] for k in KEY+["asset"]},model=model,state=state,
                        included=n.shape[1],slow=slow[i].mean(),fast=fast[i].mean(),ratio=ratio.mean(),
                        median=np.median(ratio),fraction_up=np.mean(fast[1]-slow[1]>fast[0]-slow[0])))
    t=pd.DataFrame(rows)
    t.to_csv("band_sessions.csv",index=False)
    a=t.groupby(KEY+["model","state"]).mean(numeric_only=True).groupby(
        level=["group","animal","model","state"]).mean()
    d=a.xs("NREM",level="state")-a.xs("WAKE",level="state")
    d["fraction_up"]=a.xs("WAKE",level="state").fraction_up
    assert np.allclose(d.fast-d.slow,d.ratio)
    d.drop(columns="included").to_csv("band_mice.csv")
    out=[]
    for (g,m),v in d.groupby(level=["group","model"]):
        for k in ("slow","fast","ratio","median","fraction_up"):
            x=v[k]
            null=.5 if k=="fraction_up" else 0
            out.append(dict(group=g,model=m,term=k,n=len(x),mean=x.mean(),positive=sum(x>null),
                            p=flips(x-null) if len(x)>1 else np.nan))
    b=pd.DataFrame(out)
    b.to_csv("single_bands.csv",index=False)
    print(b.query("group in ['train','test']").round(5).to_string(index=False))


if __name__=="__main__":
    run()
