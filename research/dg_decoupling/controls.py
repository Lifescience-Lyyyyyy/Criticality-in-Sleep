"""Time-order, coincidence and spike-count controls. No fitted d2 in this stage."""
import numpy as np
import pandas as pd
from factor import read,digest,STATES,rates,groups,describe,predictability
from scorelag import flips

KEY=["group","animal","date"]
rng=np.random.default_rng(724901)
DRAWS=32


def match(x):
    # Equalize each unit across states within each temporal half, without replacement.
    goal=x.sum((1,2)).min(0)
    y=np.empty_like(x)
    for s in range(2):
        for i,total in enumerate(goal):
            col=x[s,:,:,i].ravel()
            y[s,:,:,i]=rng.multivariate_hypergeometric(col,int(total)).reshape(x.shape[1:3])
    assert np.array_equal(y.sum((1,2))[0],goal) and np.array_equal(y.sum((1,2))[1],goal)
    return y


def rotate(x):
    # Independent circular offset per unit and block preserves that block's counts.
    t=(np.arange(50)[None,:,None]+rng.integers(0,50,size=(len(x),1,x.shape[2])))%50
    return np.take_along_axis(x,t,axis=1)


def features(y,n):
    res=describe(y[n:])
    return dict(sync=res["sync"],memory=res["memory"],s_center=res["s_center"],
                m_center=res["m_center"],r2=predictability(y,n))


def controls():
    rows=[]
    for r in read('fresh'):
        if r['reason']!='pass':continue
        with np.load(r['asset']+".npz") as f:
            a=f["DG"]
        assert digest(a)==r["DG"]
        k=a.shape[-1]
        x=a.reshape(2,-1,50,10,k).sum(3,dtype=np.int64)
        ix=groups(np.array(r["shank"]))
        n=(r["blocks"]+1)//2
        meta={k:r[k] for k in KEY+["asset"]}
        for i,s in enumerate(STATES[:2]):
            rows.append(dict(meta,state=s,model="observed",**features(rates(x[i],ix),n),kept=1.0))
        for trial in range(DRAWS):
            z=np.concatenate([match(x[:,:n]),match(x[:,n:])],axis=1)
            for i,s in enumerate(STATES[:2]):
                order=rng.random((r["blocks"],50)).argsort(axis=1)
                shuffled=np.take_along_axis(x[i],order[:,:,None],axis=1)
                for name,v in [("thinned",z[i]),("unit_shift",rotate(x[i])),("shuffle_time",shuffled)]:
                    y=rates(v,ix)
                    rows.append(dict(meta,state=s,model=name,**features(y,n),kept=v.sum()/x[i].sum()))
    a=pd.DataFrame(rows)
    assert np.isfinite(a.select_dtypes("number")).all().all()
    q=a.groupby(KEY+["asset","state","model"]).mean(numeric_only=True)
    b=q.sync.unstack()
    assert np.allclose(b.observed,b.shuffle_time)
    q.to_csv("surrogate.csv")
    return q.reset_index()


def summaries(q):
    data=pd.read_csv("observations.csv")
    v=data.set_index(["state",*KEY,"asset"])
    w,n=v.loc["WAKE"],v.loc["NREM"]
    split=pd.DataFrame(index=n.index)
    avg=(w+n)/2
    diff=n-w
    split["mix"]=diff.weight*(avg.plus-avg.minus)
    split["sum_persistence"]=avg.weight*diff.plus
    split["difference_persistence"]=(1-avg.weight)*diff.minus
    assert np.allclose(split.sum(axis=1),diff.memory)
    split["memory"]=diff.memory
    split["block_mean"]=diff.baseline
    split["within_block"]=diff.within
    split["boundary"]=diff.edge
    assert np.allclose(split.iloc[:,-3:].sum(axis=1),diff.memory)
    split.to_csv("persistence.csv")
    pieces=split.groupby(level=KEY).mean().groupby(level=["group","animal"]).mean()
    print(pieces.groupby(level=0).mean().round(4).to_string())
    output=[]
    for tag,t in [('empirical',data)]+list(q.groupby("model")):
        d=t.groupby(KEY+["state"]).mean(numeric_only=True).groupby(
            level=["group","animal","state"]).mean()
        for g,u in d.groupby(level=0):
            for k in u.columns:
                b=u[k].unstack()
                a=b.NREM-b.WAKE
                omit=(a.sum()-a)/(len(a)-1) if len(a)>1 else a
                output.append(dict(group=g,model=tag,key=k,n=len(a),wake=b.WAKE.mean(),
                               nrem=b.NREM.mean(),change=a.mean(),positive=sum(a>0),p=flips(a) if len(a)>1 else np.nan,
                               low=omit.min(),high=omit.max()))
    out=pd.DataFrame(output)
    out.to_csv("state_changes.csv",index=False)
    print(out.query("model=='empirical' and key in ['memory','own_r2','sync','m_center','s_center']").round(4).to_string(index=False))


if __name__=="__main__":
    summaries(controls())
