"""Post hoc check: exact held-out error split, strictly prior baseline and lag profile."""
import numpy as np
import pandas as pd
from factor import read,digest,groups,rates,STATES,history,LAGS
from scorelag import flips


def check(a,n):
    h=history(a)
    y=a[:,6:]
    x=np.dstack([np.ones_like(y),h])
    beta=np.linalg.lstsq(x[:n].reshape(-1,4),y[:n].ravel(),rcond=None)[0]
    e0=y[n:]-y[:n].mean()
    e=y[n:]-x[n:]@beta
    total=np.mean(e0**2)
    gain=1-np.mean(e**2)/total
    level=(np.mean(e0.mean(1)**2)-np.mean(e.mean(1)**2))/total
    fluct=(np.mean(e0.var(1))-np.mean(e.var(1)))/total
    assert np.isclose(gain,level+fluct)
    # Predict bins 25..49. First 20 bins and latest 5 bins are always disjoint.
    target=a[:,25:]
    mean=np.broadcast_to(a[:,:20].mean(1,keepdims=True),target.shape)
    denominator=np.sum((target[n:]-target[:n].mean())**2)
    recent=h[:,19:]
    assert np.array_equal(recent[:,0,-1],a[:,20])
    def r2(*parts):
        X=np.dstack([np.ones_like(target),*parts])
        w=np.linalg.lstsq(X[:n].reshape(-1,X.shape[2]),target[:n].ravel(),rcond=None)[0]
        return 1-np.sum((target[n:]-X[n:]@w)**2)/denominator
    before=r2(mean)
    alone=r2(recent)
    joint=r2(mean,recent)
    return dict(full=gain,between=level,within=fluct,earlier=before,recent=alone,
                added=joint-before,full_prior=joint,unique_earlier=joint-alone)


def run():
    rows=[]
    for r in read("fresh"):
        if r["reason"]!="pass":continue
        with np.load(r["asset"]+".npz") as f:
            x=f["DG"]
        assert digest(x)==r["DG"]
        ix=groups(np.array(r["shank"]))
        n=(r["blocks"]+1)//2
        for i,s in enumerate(STATES[:2]):
            q=rates(x[i].reshape(len(x[i]),50,10,-1).sum(2),ix)
            m=pd.DataFrame([check(a,n) for a in q.transpose(2,0,1)]).mean().to_dict()
            y=q[n:]-q[n:].mean(1,keepdims=True)
            a,b=(y/y.std((0,1))).transpose(2,0,1)
            m["c0"]=np.mean(a*b)
            for k in (1,2,3,5,10,20):
                m["c"+str(k)]=.5*np.mean(a[:,k:]*b[:,:-k]+b[:,k:]*a[:,:-k])
            m["recent_cross"]=np.mean([m["c"+str(k)] for k in LAGS])
            m["peak"]=m["c0"]-m["recent_cross"]
            rows.append(dict({k:r[k] for k in ["group","animal","date","asset"]},state=s,**m))
    a=pd.DataFrame(rows)
    k=["state","asset"]
    old=pd.read_csv("observations.csv").set_index(k).loc[a.set_index(k).index]
    assert np.allclose(a.full,old.own_r2) and np.allclose(a.c0,old.s_center)
    a.to_csv("past_sessions.csv",index=False)
    v=a.groupby(["group","animal","date","state"]).mean(numeric_only=True).groupby(
        level=["group","animal","state"]).mean()
    v.to_csv("past_animals.csv")
    out=[]
    for g,t in v.groupby(level=0):
        for k in t:
            z=t[k].unstack()
            d=z.NREM-z.WAKE
            out.append(dict(group=g,term=k,wake=z.WAKE.mean(),nrem=z.NREM.mean(),
                      delta=d.mean(),positive=sum(d>0),n=len(d),p=flips(d) if len(d)>1 else np.nan))
    u=pd.DataFrame(out)
    u.to_csv("past_changes.csv",index=False)
    print(u.query("group=='test'").round(5).to_string(index=False))


if __name__=="__main__":
    run()
