"""Same target, same number of seconds, progressively earlier histories."""
import json
import numpy as np
import pandas as pd
from history import score
from lag import population,recent_and_old


def last(x):
    z=recent_and_old(x,"main")
    # Last prediction time is 18 s. Far = bins 0..3, recent = bins 4..7.
    return np.concatenate([z[:,:,-1,:],z[:,:,0,3:]],axis=2)


def design(row):
    with np.load(row["asset"]+".npz") as z:
        def rate(k):
            x=z[k]
            return x.reshape(len(x),500,-1,x.shape[-1]).sum(2)
        y,p=rate("CA3"),rate("CA1")
    seed=int(row["asset"][:8],16)
    h=min(10,y.shape[2]//2,p.shape[2]//2)
    a=last(population(y,h,seed))
    b=last(p.mean(2)[None])
    q=a.reshape(12,2,*a.shape[1:])[:,::-1].reshape(a.shape)
    d=np.concatenate([a,np.broadcast_to(b,a.shape)[:,:,1:],q[:,:,3:]],axis=-1).reshape(-1,11)
    c=d.T@d
    return c/c[0,0]


def compare(train,test,blocks):
    base=[1,2,5,6,7,8]
    def fit(*cols):return 100*score(train,test,base+list(cols))
    zero=fit()
    a,b=blocks
    near,far,both=fit(a),fit(b),fit(a,b)
    return dict(baseline=zero,near=near-zero,far=far-zero,both=both-zero,difference=near-far,
                near_unique=both-far,far_unique=both-near)


if __name__=="__main__":
    # Only the label changes when spiking at t >= 18 s changes.
    x=np.random.default_rng(0).normal(size=(2,30,500))
    z=last(x)
    x[:,15:,450:]+=100
    assert np.array_equal(z[:,:,1:],last(x)[:,:,1:])
    x[:,15:,:200]+=10
    assert np.array_equal(z[:,:,1:4],last(x)[:,:,1:4])
    assert not np.allclose(z[:,:,4],last(x)[:,:,4])
    rows=[(r,design(r)) for r in json.load(open("pairs.json")) if r["area"]=="CA3"]
    means={a:np.mean([c for r,c in rows if r["animal"]==a],axis=0) for a in sorted({r["animal"] for r,c in rows})}
    out=[]
    for r,c in rows:
        tr=np.mean([v for a,v in means.items() if a!=r["animal"]],axis=0)
        for label,cols in [("own",(3,4)),("peer",(9,10))]:
            out.append(dict(asset=r["asset"],animal=r["animal"],cohort=r["ds"],source=label,**compare(tr,c,cols)))
    s=pd.DataFrame(out)
    v=s.groupby(["source","cohort","animal"]).mean(numeric_only=True).reset_index()
    print(v.groupby("source").mean(numeric_only=True).round(4).to_string())
    print(v.groupby(["source","cohort"]).mean(numeric_only=True).round(4).to_string())
    print((v.set_index(["source","cohort","animal"])>0).groupby(level=0).sum())
    print(v[v.source=="own"].round(3).to_string(index=False))
    s.to_csv("time_sessions.csv",index=False,float_format="%.12g")
    v.to_csv("time_animals.csv",index=False,float_format="%.12g")
